"""Export private monitoring evidence from trusted local assets only."""

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from agentweather.core.config import load_policies
from agentweather.core.logging import run_logged
from agentweather.data.backfill import read_historical_policy
from agentweather.models.inference import FEATURE_SIGNATURE, LocalReferenceModels, constrain
from agentweather.models.reference import SUPPORTED, calendar, read_reference, references
from agentweather.monitoring.contracts import MonitoringReport, ReferenceEvidence
from agentweather.monitoring.drift import (
    FEATURE_NAMES,
    PAIR_KEY,
    DriftPolicy,
    Windows,
    feature_drift,
    hourly_coverage,
    track_performance,
)
from agentweather.monitoring.explain import explain_random_forest
from agentweather.monitoring.ledger import LocalLedger
from agentweather.monitoring.telemetry import summarize
from agentweather.schemas.weather import Output

TELEMETRY_SCOPES = (
    ("agents", "private_review"),
    ("agents", "retrospective_reference"),
    ("ingestion", "private_review"),
    ("ingestion", "dry_run"),
)


def reference_evidence(args, city) -> ReferenceEvidence:
    manifest_path = args.bundle / "manifest.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != args.dataset_sha256.lower():
        raise ValueError("untrusted data manifest")
    manifest, rows = read_reference(args.bundle)
    inventory = LocalReferenceModels(
        args.inventory,
        report_sha256=args.report_sha256,
        city_id=city.city_id,
    )
    source = inventory.report
    if (
        manifest["city_id"] != city.city_id
        or source["dataset"] != manifest["dataset_version"]
        or source["label_sha256"] != manifest["checksums_sha256"]["labels.csv.gz"]
        or not (rows["available_at"] - rows["valid_at"]).eq(pd.Timedelta(days=100)).all()
    ):
        raise ValueError("model and label provenance mismatch")
    config_text = (args.config / "drift.yaml").read_bytes()
    policy = DriftPolicy.model_validate(load_policies(args.config)["drift"])
    split = manifest["splits"]["test"]
    end = pd.Timestamp(split["end_exclusive"])
    windows = Windows.trailing(end, pd.Timestamp(manifest["as_of"]), policy)
    horizon = args.horizon
    valid = pd.date_range(windows.start, end, freq="h", inclusive="left")
    origins = valid - pd.Timedelta(hours=horizon)
    if (
        origins.min() < pd.Timestamp(split["start"])
        or end > pd.Timestamp.now(tz="UTC")
        or origins.min() < inventory.fit_cutoff(Output.TEMPERATURE)
    ):
        raise ValueError("monitoring window exceeds preserved test scope")
    retained = origins + pd.Timedelta(hours=24) < end
    scoring_valid = valid[retained]
    scoring_origins = origins[retained]
    explanation_origin = end - pd.Timedelta(hours=25)
    explanation_times = pd.date_range(
        explanation_origin + pd.Timedelta(hours=1), periods=24, freq="h"
    )
    feature_frame = pd.DataFrame(calendar(valid, city.timezone), columns=FEATURE_NAMES, index=valid)
    performance = []
    quality = {}
    explanations = {}
    for output in SUPPORTED:
        reference = references(rows, output)
        quality[output] = {
            "status": "observed",
            **hourly_coverage(
                reference["available_at"],
                start=windows.start,
                end=windows.end,
                as_of=windows.evaluated_as_of,
            ),
        }
        model = inventory.load(output, "random_forest", timezone=city.timezone)
        if inventory.fit_cutoff(output) != inventory.fit_cutoff(Output.TEMPERATURE):
            raise ValueError("inconsistent model fit cutoff")
        raw = model.predict(scoring_valid)
        pred = raw.copy()
        finite = np.isfinite(raw)
        pred[finite] = constrain(output, raw[finite])
        pred[~finite] = np.nan
        predictions = pd.DataFrame(
            {
                "city_id": city.city_id,
                "origin": scoring_origins,
                "valid_at": scoring_valid,
                "horizon_hours": horizon,
                "output": output.value,
                "prediction": pred,
            }
        )
        labels = rows.loc[
            rows["output"].eq(output)
            & rows["horizon_hours"].eq(horizon)
            & rows["retrospective_split"].eq("test"),
            [*PAIR_KEY, "available_at", "value"],
        ].rename(columns={"value": "actual"})
        performance.append(
            track_performance(
                predictions,
                labels,
                city_id=city.city_id,
                output=output,
                horizon=horizon,
                windows=windows,
                policy=policy,
            )
        )
        explanations[output] = explain_random_forest(model, explanation_times)
    for output in (Output.AQI, Output.UV):
        quality[output] = {
            "status": "unavailable",
            "expected_hours": len(valid),
            "released_hours": 0,
            "pending_hours": 0,
            "missing_hours": len(valid),
            "coverage_fraction": None,
        }
        explanations[output] = {"status": "unsupported", "reason": "ml_target_disabled"}
    policy_sha = hashlib.sha256(config_text).hexdigest()
    signature = {
        "run": source["run_id"],
        "model_report": args.report_sha256.lower(),
        "dataset": args.dataset_sha256.lower(),
        "drift_policy": policy_sha,
        "horizon": horizon,
        "start": windows.start.isoformat(),
        "end": windows.end.isoformat(),
        "as_of": windows.evaluated_as_of.isoformat(),
        "method": "phase06-1",
    }
    evidence_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    return ReferenceEvidence(
        city_id=city.city_id,
        dataset_version=source["dataset"],
        run_id=source["run_id"],
        feature_signature=FEATURE_SIGNATURE,
        policy_sha256=policy_sha,
        report_sha256=args.report_sha256.lower(),
        dataset_manifest_sha256=args.dataset_sha256.lower(),
        version=evidence_id,
        windows=windows,
        feature_drift=feature_drift(feature_frame, windows, policy),
        performance=performance,
        coverage=quality,
        explanations=explanations,
        explanation_origin=explanation_origin,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", action="store_true")
    parser.add_argument("--city", default="lahore")
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--report-sha256")
    parser.add_argument("--dataset-sha256")
    parser.add_argument("--config", type=Path, default=Path("configs"))
    parser.add_argument("--ledger", type=Path, default=Path("artifacts/phase06/executions.sqlite3"))
    parser.add_argument("--horizon", type=int, default=24, choices=range(1, 25))
    args = parser.parse_args()
    if args.schema:
        print(
            json.dumps(
                {"$schema": "https://json-schema.org/draft/2020-12/schema"}
                | MonitoringReport.model_json_schema(),
                indent=2,
            )
        )
        return
    pins = (args.bundle, args.inventory, args.report_sha256, args.dataset_sha256)
    if any(pins) and not all(pins):
        parser.error("supply both manifests and pins for reference analytics")
    (city,) = read_historical_policy(args.config).select_cities([args.city])
    now = datetime.now(UTC)
    start = now - timedelta(days=7)
    ledger = LocalLedger(args.ledger)
    health = []
    for kind, domain in TELEMETRY_SCOPES:
        records, truncated = ledger.read(
            city_id=city.city_id, kind=kind, domain=domain, start=start, end=now
        )
        health.append(
            {
                "kind": kind,
                "domain": domain,
                "start": start,
                "end_exclusive": now,
                "truncated": truncated,
                **summarize(records, city_id=city.city_id, kind=kind, domain=domain),
            }
        )
    start_review = perf_counter()
    reference = reference_evidence(args, city) if all(pins) else None
    logger = logging.getLogger("agentweather.monitoring")
    if reference:
        logger.info(
            "explainability_completed",
            extra={
                "city_id": city.city_id,
                "run_id": reference.run_id,
                "status": "completed",
                "duration_ms": (perf_counter() - start_review) * 1000,
                "window_rows": sum(item.count or 0 for item in reference.explanations.values()),
            },
        )
    result = MonitoringReport(
        city_id=city.city_id,
        generated_at=now,
        executions=health,
        reference=reference,
    )
    logger.info(
        "monitoring_completed",
        extra={
            "city_id": city.city_id,
            "duration_ms": (perf_counter() - start_review) * 1000,
            "status": "completed",
        },
    )
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    raise SystemExit(run_logged(main))
