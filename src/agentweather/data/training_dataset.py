"""Build per-city retrospective reference datasets with explicit provenance and time cutoffs."""

import gzip
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from agentweather.data.datasets import input_names
from agentweather.data.feature_pipeline import feature_rows, target_rows
from agentweather.data.quality import HOUR, UNITS, Measure, PipelinePolicy, require_hour
from agentweather.schemas.cities import City, is_synthetic_city
from agentweather.schemas.weather import Output, SourceKind

ERA5_REFERENCE = ("open_meteo", "era5", SourceKind.REANALYSIS)
REFERENCE_ID = "open_meteo_era5"
FEATURE_METADATA = ("city_id", "origin", "data_class", "reference_id")
LICENSES = (
    "https://open-meteo.com/en/licence",
    "https://open-meteo.com/en/terms",
    "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels",
)
HORIZON = 24
SCHEMA_VERSION = 1


def validate_reference(city: City, records: list[Measure], start: datetime, end: datetime):
    """Fail closed on mixed city, unknown lineage, synthetic identities and corrupt input."""
    if not records or is_synthetic_city(city.city_id):
        raise ValueError("approved real city reference required")
    seen = set()
    for item in records:
        if (
            item.city_id != city.city_id
            or (item.provider, item.source_ref, item.source_kind) != ERA5_REFERENCE
            or item.metric not in UNITS
            or not item.attribution
            or not np.isfinite(item.value)
            or not start <= require_hour(item.source_at) < end
            or item.source_at > item.available_at
            or item.identity in seen
        ):
            raise ValueError("invalid or mixed reference provenance")
        seen.add(item.identity)


@dataclass(frozen=True)
class TimeSplit:
    name: str
    start: pd.Timestamp
    end: pd.Timestamp

    def origin_mask(self, origins: pd.Series) -> pd.Series:
        return (origins >= self.start) & (origins + HORIZON * HOUR < self.end)


def chronological(first: datetime, stop: datetime) -> tuple[TimeSplit, ...]:
    start, end = pd.Timestamp(require_hour(first)), pd.Timestamp(require_hour(stop))
    hours = (end - start) // HOUR
    bounds = (start, start + int(hours * 0.7) * HOUR, start + int(hours * 0.85) * HOUR, end)
    intervals = tuple(zip(bounds[:-1], bounds[1:], strict=True))
    if min((right - left) // HOUR for left, right in intervals) <= HORIZON:
        raise ValueError("time range too short for three purged splits")
    return tuple(
        TimeSplit(name, left, right)
        for name, (left, right) in zip(("train", "validation", "test"), intervals, strict=True)
    )


def walk_forward(train: TimeSplit, *, folds: int = 3) -> list[dict]:
    """Expanding-window fold definition, with a fixed horizon embargo."""
    if not 1 <= folds <= 10:
        raise ValueError("expected between one and ten folds")
    hours = (train.end - train.start) // HOUR
    block = hours // (folds + 2)
    if block <= HORIZON:
        return []
    return [
        {
            "train_start": train.start.isoformat(),
            "train_origin_end_exclusive": (
                train.start + pos * block * HOUR - 24 * HOUR
            ).isoformat(),
            "validation_start": (train.start + pos * block * HOUR).isoformat(),
            "validation_origin_end_exclusive": (
                train.start + ((pos + 1) * block - HORIZON) * HOUR
            ).isoformat(),
            "training_label_availability_cutoff": (train.start + pos * block * HOUR).isoformat(),
        }
        for pos in range(2, folds + 2)
    ]


@dataclass
class TrainingDataset:
    features: pd.DataFrame
    labels: pd.DataFrame
    splits: tuple[TimeSplit, ...]
    city_id: str

    def validate(self) -> None:
        _require_real(self.features, self.city_id)
        _require_real(self.labels, self.city_id)
        if (
            not (
                self.labels["provider"].eq(ERA5_REFERENCE[0])
                & self.labels["source_ref"].eq(ERA5_REFERENCE[1])
                & self.labels["source_kind"].eq(ERA5_REFERENCE[2])
            )
            .fillna(False)
            .all()
        ):
            raise ValueError("invalid export label provenance")

    def supervised(
        self,
        split: str,
        output: Output,
        horizon: int,
        *,
        labels_known_at: datetime | None = None,
        retrospective: bool = False,
    ) -> pd.DataFrame:
        """Aligned inputs and label mask. A model picks its available labels."""
        if not 1 <= horizon <= HORIZON:
            raise ValueError("invalid horizon")
        self.validate()
        window = next(item for item in self.splits if item.name == split)
        features = self.features.loc[window.origin_mask(self.features["origin"])]
        partition = "retrospective_split" if retrospective else "split"
        eligible = (
            self.labels["horizon_hours"].eq(horizon)
            & self.labels["output"].eq(output.value)
            & self.labels[partition].eq(split)
        )
        if labels_known_at is not None:
            eligible &= self.labels["available_at"].le(require_hour(labels_known_at))
        labels = self.labels.loc[eligible, ["origin", "value", "direction_sin", "direction_cos"]]
        return features.merge(labels, on="origin", how="left", validate="one_to_one").assign(
            label_available=lambda frame: frame["value"].notna()
        )

    def reference_series(self, split: str, output: Output, *, known_at: datetime) -> pd.Series:
        """Hourly reference series for naive and statistical models; gaps stay NaN."""
        self.validate()
        window = next(item for item in self.splits if item.name == split)
        labels = (
            self.labels.loc[
                self.labels["available_at"].le(require_hour(known_at))
                & self.labels["output"].eq(output.value),
                ["valid_at", "value"],
            ]
            .drop_duplicates("valid_at")
            .set_index("valid_at")["value"]
        )
        grid = pd.date_range(window.start, window.end, freq="h", inclusive="left")
        return labels.reindex(grid)


def _require_real(frame: pd.DataFrame, city_id: str) -> None:
    fields = {"city_id", "data_class", "reference_id"}
    if (
        not city_id
        or is_synthetic_city(city_id)
        or not fields.issubset(frame.columns)
        or not (
            frame["city_id"].eq(city_id)
            & frame["data_class"].eq("real")
            & frame["reference_id"].eq(REFERENCE_ID)
        )
        .fillna(False)
        .all()
    ):
        raise ValueError("unclassified or mixed dataset rows")


def build_dataset(
    city: City,
    records: list[Measure],
    *,
    start: datetime,
    end: datetime,
    as_of: datetime,
    policy: PipelinePolicy,
) -> TrainingDataset:
    validate_reference(city, records, start, end)
    if not policy.permits(ERA5_REFERENCE[0]) or any(
        reference != (ERA5_REFERENCE[0], ERA5_REFERENCE[2])
        for reference in policy.label_references.values()
    ):
        raise ValueError("explicit matching historical policy required")
    splits = chronological(start, end)
    inputs = feature_rows(city, records, start=start, end=end - HOUR, policy=policy)
    times = pd.date_range(start, end, freq="h", inclusive="left", name="origin")
    if inputs:
        stored = pd.DataFrame(inputs)
        allowed = stored["feature"].isin(input_names(policy))
        wide = stored.loc[allowed].pivot(index="origin", columns="feature", values="value")
        features = wide.reindex(times).sort_index(axis=1).reset_index()
        features.columns.name = None
    else:
        features = times.to_frame(index=False)
    features.insert(0, "city_id", city.city_id)
    features["data_class"] = "real"
    features["reference_id"] = REFERENCE_ID
    newest_start = end - HORIZON * HOUR
    produced = target_rows(
        city,
        records,
        origins=(t.to_pydatetime() for t in times if t < newest_start),
        as_of=as_of,
        policy=policy,
    )
    labels = pd.DataFrame(
        produced,
        columns=[
            "city_id",
            "origin",
            "valid_at",
            "horizon_hours",
            "output",
            "value",
            "unit",
            "direction_sin",
            "direction_cos",
            "provider",
            "source_kind",
            "available_at",
            "schema_version",
        ],
    )
    for field in ("origin", "valid_at", "available_at"):
        labels[field] = pd.to_datetime(labels[field], utc=True)
    labels["data_class"] = "real"
    labels["reference_id"] = REFERENCE_ID
    labels["source_ref"] = ERA5_REFERENCE[1]
    labels["retrospective_split"] = "purged"
    for window in splits:
        labels.loc[window.origin_mask(labels["origin"]), "retrospective_split"] = window.name
    labels["split"] = labels["retrospective_split"]
    for window in splits[:2]:
        labels.loc[
            labels["split"].eq(window.name) & labels["available_at"].gt(window.end), "split"
        ] = "withheld_availability"
    return TrainingDataset(features, labels, splits, city.city_id)


def fit_preprocessing(dataset: TrainingDataset) -> pd.DataFrame:
    """Fit missing-value medians and scaling on the purged training origins only."""
    frame = dataset.features
    _require_real(frame, dataset.city_id)
    train = frame.loc[dataset.splits[0].origin_mask(frame["origin"])].drop(
        columns=list(FEATURE_METADATA)
    )
    columns = train.columns[train.nunique() > 1]
    values = train[columns].median()
    filled = train[columns].fillna(values)
    return pd.DataFrame(
        {"median": values, "mean": filled.mean(), "scale": filled.std(ddof=0).replace(0, 1)}
    )


def sequence_inputs(
    frame: pd.DataFrame, stats: pd.DataFrame, *, length: int
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Use a single split frame. Emit only contiguous trailing input windows."""
    if length < 1 or not len(stats):
        raise ValueError("a positive length and fitted features are required")
    if not frame.empty:
        _require_real(frame, frame["city_id"].iloc[0] if "city_id" in frame else "")
    data = (frame[stats.index].fillna(stats["median"]) - stats["mean"]) / stats["scale"]
    origins = pd.DatetimeIndex(frame["origin"])
    if not origins.is_monotonic_increasing or not origins.is_unique:
        raise ValueError("expected ordered unique origins")
    ends = [
        idx
        for idx in range(length - 1, len(origins))
        if origins[idx] - origins[idx - length + 1] == (length - 1) * HOUR
        and all(
            later - earlier == HOUR
            for earlier, later in zip(
                origins[idx - length + 1 : idx], origins[idx - length + 2 : idx + 1], strict=True
            )
        )
    ]
    values = data.to_numpy(dtype=np.float32)
    windows = [values[idx - length + 1 : idx + 1] for idx in ends]
    return origins[ends], np.asarray(windows, dtype=np.float32).reshape(-1, length, len(stats))


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return gzip.compress(frame.to_csv(index=False).encode("utf-8"), mtime=0)


def write_dataset(
    dataset: TrainingDataset, records: list[Measure], root: Path, version: str, *, as_of: datetime
) -> tuple[Path, dict]:
    if not version or not version.isascii() or any(not (c.isalnum() or c in "-_") for c in version):
        raise ValueError("expected a safe dataset version")
    if not records or any(
        item.city_id != dataset.city_id
        or (item.provider, item.source_ref, item.source_kind) != ERA5_REFERENCE
        for item in records
    ):
        raise ValueError("unapproved export reference")
    dataset.validate()
    labels = dataset.labels
    if (
        not (
            labels["available_at"].le(as_of)
            & labels["available_at"].ge(labels["valid_at"])
            & labels["valid_at"].eq(
                labels["origin"] + pd.to_timedelta(labels["horizon_hours"], unit="h")
            )
            & labels["horizon_hours"].between(1, HORIZON)
        )
        .fillna(False)
        .all()
    ):
        raise ValueError("invalid export target timestamps")
    stats = fit_preprocessing(dataset)
    payloads = {
        "features.csv.gz": _csv_bytes(dataset.features),
        "labels.csv.gz": _csv_bytes(labels),
        "preprocessing.csv.gz": _csv_bytes(stats.rename_axis("feature").reset_index()),
    }
    checksums = {name: hashlib.sha256(content).hexdigest() for name, content in payloads.items()}
    input_hash = hashlib.sha256()
    for item in sorted(records, key=lambda row: row.identity):
        input_hash.update(repr(item).encode("utf-8") + b"\n")
    identity = {
        "as_of": as_of.isoformat(),
        "schema_version": SCHEMA_VERSION,
        "source_sha256": input_hash.hexdigest(),
        "checksums_sha256": checksums,
    }
    identifier = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    manifest = {
        "dataset_version": f"{version}-{identifier}",
        **identity,
        "city_id": dataset.city_id,
        "created_at": datetime.now(UTC).isoformat(),
        "reference": {"provider": "open_meteo", "dataset": "era5", "kind": "reanalysis"},
        "data_class": "real",
        "licenses": list(LICENSES),
        "attribution": sorted({credit for item in records for credit in item.attribution}),
        "normalized_measurements": len(records),
        "source_metric_counts": dict(Counter(item.metric for item in records)),
        "feature_rows": len(dataset.features),
        "target_rows": len(labels),
        "feature_missing_percent": (
            dataset.features.drop(columns=list(FEATURE_METADATA)).isna().mean() * 100
        ).to_dict(),
        "feature_names": [
            name for name in dataset.features.columns if name not in FEATURE_METADATA
        ],
        "training_preprocessing_features": list(stats.index),
        "target_names": list(Output),
        "target_counts": labels["output"].value_counts().to_dict(),
        "coverage_start": dataset.splits[0].start.isoformat(),
        "coverage_end_exclusive": dataset.splits[-1].end.isoformat(),
        "latest_inference_window_rows": HORIZON,
        "splits": {
            item.name: {
                "start": item.start.isoformat(),
                "end_exclusive": item.end.isoformat(),
                "eligible_origins": int(item.origin_mask(dataset.features["origin"]).sum()),
                "label_rows": int(labels["split"].eq(item.name).sum()),
                "labels_by_output": labels.loc[labels["split"].eq(item.name), "output"]
                .value_counts()
                .to_dict(),
                "retrospective_label_rows": int(labels["retrospective_split"].eq(item.name).sum()),
                "labels_available_by_split_end": int(
                    (
                        labels["retrospective_split"].eq(item.name)
                        & labels["available_at"].le(item.end)
                    ).sum()
                ),
            }
            for item in dataset.splits
        },
        "walk_forward": [
            fold
            | {
                "available_train_label_rows": int(
                    (
                        labels["origin"].lt(pd.Timestamp(fold["train_origin_end_exclusive"]))
                        & labels["available_at"].le(
                            pd.Timestamp(fold["training_label_availability_cutoff"])
                        )
                    ).sum()
                )
            }
            for fold in walk_forward(dataset.splits[0])
        ],
    }
    destination = root / manifest["dataset_version"]
    if destination.exists():
        previous = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
        if previous["checksums_sha256"] != checksums or any(
            hashlib.sha256((destination / name).read_bytes()).hexdigest() != checksum
            for name, checksum in checksums.items()
        ):
            raise ValueError("existing dataset conflicts with the manifest")
        return destination, previous
    root.mkdir(parents=True, exist_ok=True)
    pending = root / f".bundle-{uuid4().hex}"
    pending.mkdir()
    try:
        for name, content in payloads.items():
            (pending / name).write_bytes(content)
        (pending / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        pending.rename(destination)
    finally:
        if pending.exists():
            for name in (*payloads, "manifest.json"):
                (pending / name).unlink(missing_ok=True)
            pending.rmdir()
    return destination, manifest
