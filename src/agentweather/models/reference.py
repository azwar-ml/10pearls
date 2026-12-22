"""Release-aware evaluation of Lahore ERA5 reference forecasts."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from agentweather.data.training_dataset import HORIZON, REFERENCE_ID
from agentweather.schemas.cities import is_synthetic_city
from agentweather.schemas.weather import Output

SUPPORTED = (
    Output.TEMPERATURE,
    Output.HUMIDITY,
    Output.PRECIPITATION,
    Output.RAIN_PROBABILITY,
    Output.WIND_SPEED,
    Output.WIND_DIRECTION,
)
KEYS = ["origin", "valid_at", "horizon_hours", "output"]
TIMES = ["origin", "valid_at", "available_at"]
MIN_FIT_HOURS = 168
BASELINE_LAG = pd.Timedelta(days=105)


def read_reference(bundle: Path) -> tuple[dict, pd.DataFrame]:
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    city_id = manifest["city_id"]
    if (
        not city_id
        or is_synthetic_city(city_id)
        or manifest["schema_version"] != 1
        or manifest["data_class"] != "real"
        or manifest["reference"]
        != {"provider": "open_meteo", "dataset": "era5", "kind": "reanalysis"}
    ):
        raise ValueError("ineligible dataset manifest")
    path = bundle / "labels.csv.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["checksums_sha256"][path.name]:
        raise ValueError("label checksum mismatch")
    frame = pd.read_csv(
        path,
        dtype={
            "city_id": "string",
            "reference_id": "string",
            "data_class": "string",
            "provider": "string",
            "source_kind": "string",
            "source_ref": "string",
        },
    )
    for col in TIMES:
        frame[col] = pd.to_datetime(frame[col], utc=True, format="ISO8601")
    expected = {
        "city_id": city_id,
        "reference_id": REFERENCE_ID,
        "data_class": "real",
        "provider": "open_meteo",
        "source_kind": "reanalysis",
        "source_ref": "era5",
    }
    if (
        len(frame) != manifest["target_rows"]
        or any(not frame[col].eq(value).fillna(False).all() for col, value in expected.items())
        or not frame["output"].isin(SUPPORTED).all()
        or frame.duplicated(KEYS).any()
        or not frame["horizon_hours"].isin(range(1, HORIZON + 1)).all()
        or not frame["valid_at"]
        .eq(frame["origin"] + pd.to_timedelta(frame["horizon_hours"], unit="h"))
        .all()
        or not frame["available_at"]
        .between(frame["valid_at"], pd.Timestamp(manifest["as_of"]))
        .all()
        or not np.isfinite(frame["value"]).all()
    ):
        raise ValueError("invalid or mixed reference labels")
    return manifest, frame


def calendar(times: pd.DatetimeIndex, zone: str) -> np.ndarray:
    local = times.tz_convert(zone)
    hour = local.hour.to_numpy() / 24
    year = (local.dayofyear.to_numpy() - 1 + hour) / 365.2425
    return np.column_stack(
        [fn(2 * np.pi * cycle) for cycle in (hour, 2 * hour, year) for fn in (np.sin, np.cos)]
    )


def references(labels: pd.DataFrame, output: Output) -> pd.DataFrame:
    rows = labels.loc[labels["output"].eq(output), ["valid_at", "available_at", "value"]]
    unique = rows.drop_duplicates()
    if unique["valid_at"].duplicated().any():
        raise ValueError("conflicting reference values across forecast horizons")
    return unique.set_index("valid_at").sort_index()


def baseline(series: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    reference = series.reindex(pd.DatetimeIndex(rows["valid_at"] - BASELINE_LAG))
    known = reference["available_at"].array <= rows["origin"].array
    return np.where(known, reference["value"], np.nan)


def bounded(output: Output, values: np.ndarray) -> np.ndarray:
    if output == Output.WIND_DIRECTION:
        return values % 360
    if output in (Output.PRECIPITATION, Output.WIND_SPEED):
        return np.maximum(values, 0)
    if output in (Output.HUMIDITY, Output.RAIN_PROBABILITY):
        return np.clip(values, 0, 100 if output == Output.HUMIDITY else 1)
    return values


def metrics(output: Output, actual: np.ndarray, predicted: np.ndarray) -> dict:
    error = predicted - actual
    if output == Output.WIND_DIRECTION:
        circular = (error + 180) % 360 - 180
        return {"circular_mae_degrees": float(np.abs(circular).mean())}
    loss = float(np.mean(error**2))
    if output == Output.RAIN_PROBABILITY:
        return {"brier": loss}
    variance = float(np.var(actual))
    return {
        "rmse": loss**0.5,
        "mae": float(np.abs(error).mean()),
        "r2": 1 - loss / variance if variance else None,
    }


@dataclass
class EvaluationWindow:
    name: str
    fit_cutoff: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp

    def score_rows(self, rows: pd.DataFrame) -> pd.DataFrame:
        selected = rows["origin"].ge(self.start)
        selected &= rows["origin"].lt(self.end - pd.Timedelta(hours=HORIZON))
        return rows.loc[selected]


def windows(manifest: dict, *, walk_forward: bool = False) -> list[EvaluationWindow]:
    boundaries = manifest["splits"]
    fit = pd.Timestamp(boundaries["validation"]["start"])
    result = [
        EvaluationWindow(
            name, fit, pd.Timestamp(bounds["start"]), pd.Timestamp(bounds["end_exclusive"])
        )
        for name, bounds in boundaries.items()
        if name in {"validation", "test"}
    ]
    if walk_forward:
        for index, fold in enumerate(manifest["walk_forward"], start=1):
            result.append(
                EvaluationWindow(
                    f"fold_{index}",
                    pd.Timestamp(fold["training_label_availability_cutoff"]),
                    pd.Timestamp(fold["validation_start"]),
                    pd.Timestamp(fold["validation_origin_end_exclusive"])
                    + pd.Timedelta(hours=HORIZON),
                )
            )
    return result
