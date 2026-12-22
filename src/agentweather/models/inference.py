"""Trusted local loading and isolated retrospective inference."""

import hashlib
import json
import pickle
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Literal, Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, model_validator

from agentweather.models.candidates import SEQUENCE, FittedCalendarModel, _torch_model
from agentweather.models.reference import SUPPORTED
from agentweather.schemas.cities import CityId, is_synthetic_city
from agentweather.schemas.forecast import ForecastPoint, UtcHour
from agentweather.schemas.time import UtcTimestamp
from agentweather.schemas.weather import Output

FAMILIES = ("sarimax", "random_forest", "lstm")
FEATURE_SIGNATURE = "valid-local-hour-fourier-1-2-and-day-of-year-fourier-1:v1"
BOUNDS = {
    Output.TEMPERATURE: (-100, 70),
    Output.PRECIPITATION: (0, 500),
    Output.RAIN_PROBABILITY: (0, 1),
    Output.HUMIDITY: (0, 100),
    Output.WIND_SPEED: (0, 450),
}
CALM_KMH = 0.5


def constrain(output: Output, values: np.ndarray) -> np.ndarray:
    if output not in SUPPORTED:
        raise ValueError("output unavailable")
    if not np.isfinite(values).all():
        raise ValueError("nonfinite model response")
    return values % 360 if output == Output.WIND_DIRECTION else np.clip(values, *BOUNDS[output])


class ReferenceForecast(BaseModel):
    schema_version: Literal[1] = 1
    domain: Literal["retrospective_era5_reference"] = "retrospective_era5_reference"
    promotion: Literal["blocked"] = "blocked"
    city_id: CityId
    timezone: str
    dataset_version: str
    run_id: str
    family: Literal["sarimax", "random_forest", "lstm"]
    origin: UtcHour
    fit_cutoff: UtcHour
    generated_at: UtcTimestamp
    unavailable_outputs: tuple[Literal["aqi"], Literal["uv_index"]] = ("aqi", "uv_index")
    points: list[ForecastPoint]

    @model_validator(mode="after")
    def verify_grid(self) -> Self:
        if (
            is_synthetic_city(self.city_id)
            or not self.fit_cutoff <= self.origin <= self.generated_at
            or [item.horizon_hours for item in self.points] != list(range(1, 25))
        ):
            raise ValueError("invalid retrospective issue time or horizon grid")
        for point in self.points:
            if (
                point.valid_at != self.origin + timedelta(hours=point.horizon_hours)
                or point.aqi is not None
                or point.aqi_scale is not None
                or point.uv_index is not None
                or (point.wind_direction_deg is not None and (point.wind_speed_kmh or 0) < CALM_KMH)
            ):
                raise ValueError("invalid reference point")
            for output, (low, high) in BOUNDS.items():
                value = getattr(point, output.value)
                if value is None or not low <= value <= (
                    100 if output == Output.RAIN_PROBABILITY else high
                ):
                    raise ValueError("missing or out-of-range reference point")
        return self


class LocalReferenceModels:
    """A caller must pin the report digest from its trusted local model inventory."""

    def __init__(self, root: Path, *, report_sha256: str, city_id: str):
        self.root = root.resolve(strict=True)
        raw = (self.root / "evaluation.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != report_sha256.lower():
            raise ValueError("untrusted evaluation manifest")
        report = json.loads(raw)
        if (
            report["city"] != city_id
            or is_synthetic_city(city_id)
            or report["domain"] != "retrospective_era5_reference"
            or report["promotion"] != "blocked"
            or set(report["outputs"]) != set(SUPPORTED)
            or any(version(name) != expected for name, expected in report["packages"].items())
        ):
            raise ValueError("incompatible evaluation manifest")
        self.report = report
        self.city_id = city_id

    def _artifact(self, relative: str) -> bytes:
        path = (self.root / relative).resolve(strict=True)
        if not path.is_relative_to(self.root):
            raise ValueError("artifact outside trusted root")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.report["model_checksums_sha256"].get(relative):
            raise ValueError("artifact checksum mismatch")
        return raw

    def load(self, output: Output, family: str, *, timezone: str) -> FittedCalendarModel:
        if output not in SUPPORTED or family not in FAMILIES:
            raise ValueError("unsupported candidate")
        prefix = f"{output.value}/{family}"
        metadata = json.loads(self._artifact(f"{prefix}/model.json"))
        cutoff = self.fit_cutoff(output)
        through = pd.Timestamp(metadata["trained_through"])
        mean, scale = np.array(metadata["mean"]), np.array(metadata["scale"])
        components = 2 if output == Output.WIND_DIRECTION else 1
        if (
            metadata["name"] != family
            or metadata["output"] != output.value
            or metadata["timezone"] != timezone
            or metadata["feature_signature"] != FEATURE_SIGNATURE
            or through.tzinfo is None
            or not through < cutoff
            or mean.shape != (components,)
            or scale.shape != (components,)
            or not np.isfinite(mean).all()
            or not np.isfinite(scale).all()
            or not (scale > 0).all()
            or metadata["sequence_hours"] != (SEQUENCE if family == "lstm" else None)
        ):
            raise ValueError("incompatible model metadata")
        if family == "lstm":
            import io

            import torch

            torch.set_num_threads(1)
            model = _torch_model(torch, components)
            data = self._artifact(f"{prefix}/weights.pt")
            model.load_state_dict(
                torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            )
            model.eval()
        else:
            model = pickle.loads(self._artifact(f"{prefix}/model.pkl"))
        return FittedCalendarModel(family, output, timezone, through, mean, scale, model)

    def fit_cutoff(self, output: Output) -> pd.Timestamp:
        return pd.Timestamp(self.report["outputs"][output.value]["validation"]["fit_cutoff"])


class ReferenceInference:
    """Bounded replay of a loaded family, kept separate from operational forecasts."""

    def __init__(
        self,
        inventory: LocalReferenceModels,
        *,
        family: str,
        timezone: str,
        dataset_manifest: Path,
        dataset_manifest_sha256: str,
    ):
        self.inventory = inventory
        raw = dataset_manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest() != dataset_manifest_sha256.lower():
            raise ValueError("untrusted dataset manifest")
        manifest = json.loads(raw)
        if (
            manifest["city_id"] != inventory.city_id
            or manifest["data_class"] != "real"
            or manifest["dataset_version"] != inventory.report["dataset"]
            or manifest["checksums_sha256"]["labels.csv.gz"] != inventory.report["label_sha256"]
        ):
            raise ValueError("dataset manifest does not match the model run")
        self.cutoff = inventory.fit_cutoff(SUPPORTED[0])
        self.windows = tuple(
            (
                pd.Timestamp(manifest["splits"][name]["start"]),
                pd.Timestamp(manifest["splits"][name]["end_exclusive"]),
            )
            for name in ("validation", "test")
        )
        if (
            self.windows[0][0] != self.cutoff
            or self.windows[0][1] != self.windows[1][0]
            or not self.windows[0][0] < self.windows[0][1] < self.windows[1][1]
            or self.windows[1][1] > pd.Timestamp.now(tz="UTC")
            or any(inventory.fit_cutoff(output) != self.cutoff for output in SUPPORTED)
        ):
            raise ValueError("mixed fit cutoffs")
        self.models = {
            output: inventory.load(output, family, timezone=timezone) for output in SUPPORTED
        }
        self.family, self.timezone = family, timezone

    def predict(self, origin: datetime, *, city_id: str) -> ReferenceForecast:
        stamp = pd.Timestamp(origin)
        if (
            city_id != self.inventory.city_id
            or stamp.tzinfo is None
            or stamp.tz_convert("UTC") != stamp.tz_convert("UTC").floor("h")
            or not any(
                start <= stamp and stamp + pd.Timedelta(hours=24) < end
                for start, end in self.windows
            )
        ):
            raise ValueError("outside approved retrospective city or replay window")
        times = pd.date_range(stamp.tz_convert("UTC") + pd.Timedelta(hours=1), periods=24, freq="h")
        predictions = {}
        for output, model in self.models.items():
            raw = model.predict(times)
            if raw.shape != (24,):
                raise ValueError("invalid model horizon shape")
            if output == Output.WIND_DIRECTION:
                # The fitted model uses NaN to express an undefined mean direction.
                if np.isinf(raw).any():
                    raise ValueError("invalid direction response")
                predictions[output] = raw % 360
            else:
                predictions[output] = constrain(output, raw)
        version_id = f"{self.inventory.report['run_id']}:{self.family}"
        points = []
        for index, timestamp in enumerate(times):
            values = {output: float(values[index]) for output, values in predictions.items()}
            if values[Output.WIND_SPEED] < CALM_KMH or np.isnan(values[Output.WIND_DIRECTION]):
                values.pop(Output.WIND_DIRECTION)
            values[Output.RAIN_PROBABILITY] *= 100
            points.append(
                ForecastPoint(
                    horizon_hours=index + 1,
                    valid_at=timestamp.to_pydatetime(),
                    model_versions=dict.fromkeys(values, version_id),
                    **{key.value: value for key, value in values.items()},
                )
            )
        return ReferenceForecast(
            city_id=city_id,
            timezone=self.timezone,
            dataset_version=self.inventory.report["dataset"],
            run_id=self.inventory.report["run_id"],
            family=self.family,
            origin=origin,
            fit_cutoff=self.cutoff.to_pydatetime(),
            generated_at=datetime.now(UTC),
            points=points,
        )
