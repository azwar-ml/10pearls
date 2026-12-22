"""Descriptive statistics for city-scoped, attributed historical references."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import datetime
from math import isfinite
from pathlib import Path

from agentweather.data.quality import UNITS, Measure, require_hour
from agentweather.schemas.cities import is_synthetic_city
from agentweather.schemas.weather import Output, SourceKind

_OUTPUT_METRICS = {
    Output.AQI: ("aqi_aqicn", "aqi_openweather", "aqi_modeled"),
    Output.RAIN_PROBABILITY: ("precipitation_mm",),
} | {out: (out.value,) for out in Output if out not in {Output.AQI, Output.RAIN_PROBABILITY}}


def _number(value) -> float | None:
    return float(value) if isfinite(value) else None


def _sample_rows(
    rows: Iterable[Measure], city_id: str, start: datetime, end: datetime
) -> tuple[dict, Counter, Counter]:
    if is_synthetic_city(city_id):
        raise ValueError("reserved fixture city")
    series = defaultdict(dict)
    sources = Counter()
    excluded = Counter()
    for row in rows:
        if (
            row.city_id != city_id
            or is_synthetic_city(row.city_id)
            or "synthetic" in row.provider.casefold()
            or "synthetic" in row.source_ref.casefold()
            or row.source_kind == SourceKind.EXTERNAL_FORECAST
        ):
            raise ValueError("EDA requires a single city and approved historical references")
        if not start <= row.hour < end:
            continue
        if row.metric not in UNITS or not isfinite(row.value) or not row.source_ref:
            raise ValueError("invalid normalized EDA input")
        key = row.metric, row.provider, row.source_kind.value, row.source_ref, row.station_id
        sources[(row.provider, row.source_kind.value, row.source_ref)] += 1
        old = series[key].get(row.hour)
        if old is not None:
            excluded["additional_reference_in_hour"] += 1
        if old is None or (row.source_at, -row.available_at.timestamp()) > (
            old.source_at,
            -old.available_at.timestamp(),
        ):
            series[key][row.hour] = row
    return series, sources, excluded


def _regular_stats(series) -> dict:
    """Use only contiguous samples for diagnostics requiring regular spacing."""
    import numpy as np
    from statsmodels.tsa.stattools import adfuller, pacf

    correlations = [
        {"lag_hours": lag, "correlation": _correlation(series, series.shift(lag))}
        for lag in sorted(set(range(1, 49)) | {72, 168})
        if lag < len(series)
    ]
    # Retaining the UTC grid above ensures that row position equals elapsed time.
    runs = [run.dropna() for _, run in series.groupby(series.isna().cumsum())]
    contiguous = max(runs, key=len, default=series.iloc[:0])
    partial = []
    stationarity = {"method": "ADF", "status": "insufficient_regular_data"}
    if len(contiguous) >= 16 and contiguous.nunique() > 1:
        try:
            estimates = pacf(contiguous, nlags=min(48, len(contiguous) // 2 - 1), method="ywm")
            partial = [
                {"lag_hours": lag, "correlation": _number(value)}
                for lag, value in enumerate(estimates)
                if lag
            ]
            adf = adfuller(np.asarray(contiguous), autolag="AIC")
            stationarity = {
                "method": "ADF",
                "status": "computed",
                "statistic": _number(adf[0]),
                "p_value": _number(adf[1]),
                "lag_count": int(adf[2]),
            }
        except (ValueError, np.linalg.LinAlgError, ZeroDivisionError):
            stationarity["status"] = "numerical_limitation"
    rolling = series.rolling(24, min_periods=24)
    return {
        "autocorrelation": correlations,
        "partial_autocorrelation": partial,
        "stationarity": stationarity,
        "contiguous_diagnostic_hours": int(len(contiguous)),
        "rolling_24h": {
            "mean": [_number(value) for value in rolling.mean()],
            "std": [_number(value) for value in rolling.std(ddof=0)],
        },
    }


def _correlation(left, right) -> float | None:
    pair = left.to_frame("left").join(right.rename("right")).dropna()
    if len(pair) < 3 or pair["left"].nunique() < 2 or pair["right"].nunique() < 2:
        return None
    return _number(pair["left"].corr(pair["right"]))


def _describe(series, *, local_index, circular: bool, rain_threshold: float | None) -> dict:
    import numpy as np

    available = series.dropna()
    weights = np.exp(1j * np.deg2rad(available.to_numpy())) if circular else None

    def average(values):
        if not circular:
            return _number(values.mean())
        resultant = np.exp(1j * np.deg2rad(values)).mean()
        if abs(resultant) < 1e-10:
            return None
        angle = float(np.angle(resultant, deg=True)) % 360
        return 0.0 if angle >= 360 else angle

    mean = average(available)
    local = series.copy()
    local.index = local_index
    season = [(month % 12) // 3 for month in local.index.month]
    windows = {
        "hour": (local.index.hour, None),
        "day": (local.index.strftime("%Y-%m-%d"), None),
        "month": (local.index.strftime("%Y-%m"), None),
        "season": (season, ("DJF", "MAM", "JJA", "SON")),
    }
    patterns = {
        name: [
            {
                "period": labels[key] if labels else str(key),
                "sample_count": int(group.count()),
                "mean": average(group.dropna()) if group.count() else None,
            }
            for key, group in local.groupby(periods)
        ]
        for name, (periods, labels) in windows.items()
    }
    counts, edges = np.histogram(available, bins=12, range=(0, 360) if circular else None)
    q1, median, q3 = available.quantile([0.25, 0.5, 0.75])
    fence = 1.5 * (q3 - q1)
    # Numerical percentiles and Tukey fences do not have the same meaning for bearings.
    stats = {
        "count": int(len(available)),
        "mean": mean,
        "std": None if circular else _number(available.std(ddof=0)),
        "min": _number(available.min()),
        "max": _number(available.max()),
        "median": None if circular else _number(median),
        "iqr_outlier_count": None
        if circular
        else int(((available < q1 - fence) | (available > q3 + fence)).sum()),
        "circular_resultant_length": _number(abs(weights.mean())) if circular else None,
    }
    diagnostics = (
        {
            "direction_cos": _regular_stats(np.cos(np.deg2rad(series))),
            "direction_sin": _regular_stats(np.sin(np.deg2rad(series))),
        }
        if circular
        else {"value": _regular_stats(series)}
    )
    result = {
        "statistics": stats,
        "missing_hours": int(series.isna().sum()),
        "missing_pct": float(series.isna().mean() * 100),
        "distribution": {"edges": edges.tolist(), "counts": counts.tolist()},
        "patterns": patterns,
        "diagnostics": diagnostics,
        "hours": [stamp.isoformat() for stamp in series.index],
        "values": [_number(value) for value in series],
    }
    if rain_threshold is not None:
        wet = int((available >= rain_threshold).sum())
        result["wet_hours"] = {
            "threshold_mm": rain_threshold,
            "wet": wet,
            "dry": int(len(available) - wet),
            "wet_fraction": wet / len(available),
        }
    return result


def _daylight_check(series, latitude: float, longitude: float) -> dict:
    """Use solar elevation for a rough positive-UV night check."""
    import numpy as np

    local = series.dropna()
    idx = local.index
    year_days = np.where(idx.is_leap_year, 366, 365)
    annual = 2 * np.pi / year_days * (idx.dayofyear - 1 + (idx.hour - 12) / 24)
    equation_min = 229.18 * (
        0.000075
        + 0.001868 * np.cos(annual)
        - 0.032077 * np.sin(annual)
        - 0.014615 * np.cos(2 * annual)
        - 0.040849 * np.sin(2 * annual)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(annual)
        + 0.070257 * np.sin(annual)
        - 0.006758 * np.cos(2 * annual)
        + 0.000907 * np.sin(2 * annual)
        - 0.002697 * np.cos(3 * annual)
        + 0.00148 * np.sin(3 * annual)
    )
    lat = np.deg2rad(latitude)
    solar_hour = np.deg2rad((idx.hour * 60 + equation_min + 4 * longitude) / 4 - 180)
    elevation_sin = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(solar_hour)
    night = elevation_sin < np.sin(np.deg2rad(-6))
    return {
        "night_hours": int(night.sum()),
        "positive_uv_night_hours": int((local[night] > 0).sum()),
    }


def historical_summary(
    records: Iterable[Measure],
    *,
    city_id: str,
    timezone: str,
    start: datetime,
    end: datetime,
    dataset_version: str,
    data_class: str,
    rain_threshold: float = 0.1,
    coordinates: tuple[float, float] | None = None,
) -> dict:
    """Summarize each reference independently on an inclusive-start UTC hourly grid."""
    import numpy as np
    import pandas as pd

    start, end = require_hour(start), require_hour(end)
    if data_class != "real":
        raise ValueError("EDA requires an explicit real-data classification")
    if start >= end or rain_threshold < 0:
        raise ValueError("invalid EDA interval or rain threshold")
    grid = pd.date_range(start, end, freq="h", inclusive="left")
    local_index = grid.tz_convert(timezone)
    grouped, sources, excluded = _sample_rows(records, city_id, start, end)
    series_by_key = {}
    for key, rows in sorted(grouped.items()):
        series_by_key[key] = pd.Series({hour: row.value for hour, row in rows.items()}, dtype=float)
        series_by_key[key] = series_by_key[key].reindex(grid)
    summaries = {}
    for index, (key, series) in enumerate(series_by_key.items()):
        metric, provider, source_kind, source_ref, station_id = key
        circular = metric == "wind_direction_deg"
        rain = rain_threshold if metric == "precipitation_mm" else None
        entry = _describe(series, local_index=local_index, circular=circular, rain_threshold=rain)
        entry.update(
            metric=metric,
            unit=UNITS[metric],
            provider=provider,
            source_kind=source_kind,
            source_ref=source_ref,
            station_id=station_id,
            attribution=sorted(
                {credit for measure in grouped[key].values() for credit in measure.attribution}
            ),
        )
        if circular:
            values = series.dropna()
            speed = series_by_key.get(
                ("wind_speed_kmh", provider, source_kind, source_ref, station_id)
            )
            if speed is not None:
                values = values[speed.reindex(values.index).fillna(0) > 0]
            counts, _ = np.histogram((values + 22.5) % 360, bins=8, range=(0, 360))
            entry["wind_rose"] = dict(
                zip(("N", "NE", "E", "SE", "S", "SW", "W", "NW"), counts.tolist(), strict=True)
            )
            entry["wind_rose_matched_speed"] = speed is not None
        if metric == "uv_index" and coordinates:
            entry["daylight_check"] = _daylight_check(series, *coordinates)
        summaries[f"series_{index:03d}"] = entry
    names = list(summaries)
    keys = list(series_by_key)
    relationships = {}
    for idx, left in enumerate(keys):
        for right_idx in range(idx + 1, len(keys)):
            right = keys[right_idx]
            if left[0] == right[0] or {left[0], right[0]} & {"wind_direction_deg"}:
                continue
            correlations = relationships.setdefault(names[idx], {})
            correlations[names[right_idx]] = _correlation(series_by_key[left], series_by_key[right])
    outputs = {
        output.value: [name for name, entry in summaries.items() if entry["metric"] in metrics]
        for output, metrics in _OUTPUT_METRICS.items()
    }
    return {
        "schema_version": 1,
        "data_class": data_class,
        "city_id": city_id,
        "dataset_version": dataset_version,
        "timezone": timezone,
        "start": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "expected_hours": len(grid),
        "references_by_output": outputs,
        "missing_outputs": sorted(output for output, entries in outputs.items() if not entries),
        "series": summaries,
        "same_hour_correlation": relationships,
        "excluded": dict(excluded),
        "provenance": [
            {"provider": prov, "source_kind": kind, "source_ref": ref, "received_fields": count}
            for (prov, kind, ref), count in sorted(sources.items())
        ],
    }


def feature_target_summary(
    bundle: Path, *, city_id: str, dataset_version: str, horizon: int = 24
) -> dict:
    """Pair analytical correlations with exact supervised origins and label provenance."""
    import pandas as pd

    if is_synthetic_city(city_id) or not 1 <= horizon <= 24:
        raise ValueError("invalid feature-target analysis scope")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["city_id"] != city_id
        or manifest["data_class"] != "real"
        or manifest["dataset_version"] != dataset_version
    ):
        raise ValueError("manifest does not identify approved real city data")
    for name in ("features.csv.gz", "labels.csv.gz"):
        expected = manifest["checksums_sha256"][name]
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != expected:
            raise ValueError("dataset artifact checksum mismatch")
    reference = manifest["reference"]
    reference_id = "_".join((reference["provider"], reference["dataset"]))
    features = pd.read_csv(bundle / "features.csv.gz")
    labels = pd.read_csv(bundle / "labels.csv.gz")
    if (
        not labels["city_id"].eq(city_id).all()
        or not features["city_id"].eq(city_id).all()
        or not all(
            (frame["data_class"].eq("real") & frame["reference_id"].eq(reference_id)).all()
            for frame in (features, labels)
        )
        or not labels["source_kind"].eq(reference["kind"]).all()
        or not labels["provider"].eq(reference["provider"]).all()
        or not labels["source_ref"].eq(reference["dataset"]).all()
        or labels["provider"].str.contains("synthetic", case=False, na=True).any()
        or reference["kind"] == SourceKind.EXTERNAL_FORECAST
    ):
        raise ValueError("incompatible analytical dataset provenance")
    features = features.set_index(pd.to_datetime(features.pop("origin"), utc=True))
    features = features[manifest["feature_names"]].select_dtypes("number")
    labels = labels[
        labels["horizon_hours"].eq(horizon) & labels["retrospective_split"].eq("train")
    ].copy()
    labels.index = pd.DatetimeIndex(pd.to_datetime(labels["origin"], utc=True))
    valid_at = pd.to_datetime(labels["valid_at"], utc=True)
    if (
        not features.index.is_unique
        or labels.duplicated(["origin", "output"]).any()
        or not valid_at.eq(labels.index + pd.Timedelta(hours=horizon)).all()
    ):
        raise ValueError("invalid analysis origin or target timestamps")
    result = {}
    for output, group in labels.groupby("output"):
        # A bearing is circular. Use its unit-vector components for analytical correlations.
        components = (
            ("direction_sin", "direction_cos") if output == Output.WIND_DIRECTION else ("value",)
        )
        result[output] = {
            "labels_with_features": int(group.index.isin(features.index).sum()),
            "correlations": {
                name: {col: _correlation(features[col], group[name]) for col in features}
                for name in components
            },
        }
    return {"analysis_scope": "retrospective_train", "horizon_hours": horizon, "outputs": result}
