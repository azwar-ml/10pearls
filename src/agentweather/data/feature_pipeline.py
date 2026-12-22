"""Causal hourly features and exact-timestamp targets from canonical measurements."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from math import cos, radians, sin, tau
from statistics import fmean, median, pstdev
from zoneinfo import ZoneInfo

from agentweather.core.constants import FORECAST_HORIZON_HOURS
from agentweather.data.quality import HOUR, UNITS, Measure, PipelinePolicy, require_hour
from agentweather.data.sources.records import aware_utc
from agentweather.schemas.cities import City
from agentweather.schemas.weather import Output, SourceKind

# Bearings are transformed before arithmetic aggregation.
SERIES = tuple(key for key in UNITS if key != "wind_direction_deg") + ("wind_sin", "wind_cos")


@dataclass(frozen=True)
class Cell:
    value: float | None = None
    provider: str = ""
    method: str = "missing"
    age_hours: float | None = None
    fallback: bool = False


@dataclass(frozen=True)
class SeasonalProfile:
    fitted_through: datetime
    medians: dict[tuple[str, str, int, int], float]


def _hours(start: datetime, end: datetime):
    cursor = require_hour(start)
    end = require_hour(end)
    while cursor <= end:
        yield cursor
        cursor += HOUR


def _candidate_index(records, city, start, end, as_of, policy):
    index = defaultdict(list)
    for item in records:
        if (
            item.city_id == city.city_id
            and start <= item.hour <= end
            and item.available_at <= as_of
            and policy.permits(item.provider)
            and item.source_kind != SourceKind.EXTERNAL_FORECAST
        ):
            index[item.hour, item.metric].append(item)
    return index


def _pick(candidates: Iterable[Measure], policy: PipelinePolicy) -> Measure | None:
    order = {provider: idx for idx, provider in enumerate(policy.priority)}
    return min(
        candidates,
        key=lambda row: (
            order.get(row.provider, len(order)),
            -row.source_at.timestamp(),
            row.available_at,
            row.provider,
            row.source_ref,
            row.station_id,
        ),
        default=None,
    )


def _feature_candidates(items, policy, limit):
    visible = [row for row in items if row.available_at <= limit]
    # Reanalysis can fill weather-feature gaps only under an explicit compatibility policy.
    return [row for row in visible if row.source_kind in policy.feature_kinds]


def fit_seasonal(
    city: City, records: Iterable[Measure], *, train_end: datetime, policy: PipelinePolicy
) -> SeasonalProfile:
    cutoff = require_hour(train_end)
    grouped = defaultdict(list)
    samples = defaultdict(list)
    zone = ZoneInfo(city.timezone)
    for row in records:
        if (
            row.city_id == city.city_id
            and row.hour <= cutoff
            and row.available_at <= cutoff
            and row.metric not in {"precipitation_mm", "wind_direction_deg"}
            and not row.metric.startswith("aqi_")
            and policy.permits(row.provider)
            and row.source_kind in policy.feature_kinds
        ):
            samples[row.hour, row.metric].append(row)
    for (hour, metric), values in samples.items():
        row = _pick(values, policy)
        local = hour.astimezone(zone)
        grouped[city.city_id, metric, local.weekday(), local.hour].append(row.value)
    return SeasonalProfile(cutoff, {key: median(values) for key, values in grouped.items()})


def feature_rows(
    city: City,
    records: Iterable[Measure],
    *,
    start: datetime,
    end: datetime,
    policy: PipelinePolicy,
    seasonal: SeasonalProfile | None = None,
) -> list[dict]:
    """Replay each origin against data available by that origin."""
    start, end = require_hour(start), require_hour(end)
    if seasonal:
        fitted = require_hour(seasonal.fitted_through)
        if fitted >= start:
            raise ValueError("seasonal fit must end before the first transformed origin")
    warmup = start - HOUR * policy.context_hours
    index = _candidate_index(records, city, warmup, end, end, policy)
    context = policy.context_hours * HOUR
    index = {
        key: eligible
        for key, candidates in index.items()
        if (eligible := [item for item in candidates if item.available_at <= item.hour + context])
    }
    result = []
    if not index and not seasonal:
        if policy.calendar_only_origins:
            history = dict.fromkeys(SERIES, [Cell()] * (policy.context_hours + 1))
            for origin in _hours(start, end):
                result.extend(_engineered(city, origin, history, policy))
        return result
    for origin in _hours(start, end):
        history = _series(city, index, origin, policy, seasonal)
        available = any(
            cell.method == "observed"
            for metric in SERIES
            for cell in history[metric][-policy.feature_presence_hours :]
        )
        if available or policy.calendar_only_origins:
            result.extend(_engineered(city, origin, history, policy))
    return result


def _series(city, index, origin, policy, seasonal):
    series = defaultdict(list)
    last = {}
    primary = policy.priority[0] if policy.priority else ""
    zone = ZoneInfo(city.timezone)
    for hour in _hours(origin - HOUR * policy.context_hours, origin):
        for metric in UNITS:
            item = _pick(_feature_candidates(index.get((hour, metric), []), policy, origin), policy)
            cell = Cell()
            if item:
                cell = Cell(
                    item.value,
                    item.provider,
                    "observed",
                    (origin - item.source_at) / HOUR,
                    item.provider != primary,
                )
                last[metric] = (hour, cell)
            elif metric != "precipitation_mm":
                cell = _fill(last.get(metric), hour, metric, seasonal, city.city_id, zone, policy)
            if metric == "wind_direction_deg":
                for name, transform in (("wind_sin", sin), ("wind_cos", cos)):
                    series[name].append(
                        Cell(
                            transform(radians(cell.value)) if cell.value is not None else None,
                            cell.provider,
                            cell.method,
                            cell.age_hours,
                            cell.fallback,
                        )
                    )
            else:
                series[metric].append(cell)
    return series


def _fill(previous, hour, metric, seasonal, city_id, zone, policy):
    if previous:
        prior_hour, cell = previous
        if hour - prior_hour <= HOUR * policy.max_forward_fill_hours:
            return Cell(cell.value, cell.provider, "forward_fill", cell.age_hours, cell.fallback)
    if seasonal:
        local = hour.astimezone(zone)
        value = seasonal.medians.get((city_id, metric, local.weekday(), local.hour))
        if value is not None:
            return Cell(value, method="train_seasonal")
    return Cell()


def _calendar(origin, zone):
    local = origin.astimezone(ZoneInfo(zone))
    return {
        "utc_hour": origin.hour,
        "local_hour": local.hour,
        "local_weekday": local.weekday(),
        "local_monthday": local.day,
        "local_month": local.month,
        "local_fold": local.fold,
        "utc_offset_minutes": local.utcoffset().total_seconds() / 60,
        "hour_sin": sin(tau * local.hour / 24),
        "hour_cos": cos(tau * local.hour / 24),
        "weekday_sin": sin(tau * local.weekday() / 7),
        "weekday_cos": cos(tau * local.weekday() / 7),
        "month_sin": sin(tau * (local.month - 1) / 12),
        "month_cos": cos(tau * (local.month - 1) / 12),
    }


def _engineered(city, origin, history, policy):
    def row(name, value, cell=None):
        cell = cell if cell is not None else Cell(method="derived")
        return {
            "city_id": city.city_id,
            "origin": origin,
            "feature": name,
            "value": float(value),
            "provider": cell.provider,
            "method": cell.method,
            "schema_version": policy.schema_version,
        }

    for name, value in _calendar(origin, city.timezone).items():
        yield row(name, value)
    for metric in SERIES:
        cells = history[metric]
        current = cells[-1]
        yield row(f"{metric}_missing", int(current.method != "observed"))
        yield row(f"{metric}_fallback", int(current.fallback))
        if current.value is not None:
            yield row(metric, current.value, current)
        if current.age_hours is not None:
            yield row(f"{metric}_age_hours", current.age_hours)
        for lag in policy.lags_hours:
            earlier = cells[-lag - 1]
            if earlier.value is not None:
                yield row(f"{metric}_lag_{lag}h", earlier.value, earlier)
        previous = cells[-2].value
        if current.value is not None and previous is not None:
            yield row(f"{metric}_delta_1h", current.value - previous)
        for width in policy.rolling_windows_hours:
            values = [cell.value for cell in cells[-width:]]
            if all(value is not None for value in values):
                summary = (fmean(values), min(values), max(values), pstdev(values))
                for name, value in zip(("mean", "min", "max", "std"), summary, strict=True):
                    yield row(f"{metric}_{name}_{width}h", value)
    temp, humidity = history["temperature_c"][-1].value, history["humidity_pct"][-1].value
    if temp is not None and humidity is not None:
        yield row("temperature_humidity_interaction", temp * humidity / 100)


def target_rows(
    city: City,
    records: Iterable[Measure],
    *,
    origins: Iterable[datetime],
    as_of: datetime,
    policy: PipelinePolicy,
) -> list[dict]:
    origins = sorted({require_hour(origin) for origin in origins})
    if not origins:
        return []
    cutoff = aware_utc(as_of)
    mature = cutoff - HOUR * policy.label_delay_hours
    index = _candidate_index(records, city, origins[0], mature, cutoff, policy)
    metric_by_output = {
        Output.AQI: policy.aqi_metric,
        Output.RAIN_PROBABILITY: "precipitation_mm",
    }
    result = []
    for origin in origins:
        if origin + HOUR * FORECAST_HORIZON_HOURS > mature:
            continue
        for horizon in range(1, FORECAST_HORIZON_HOURS + 1):
            valid = origin + horizon * HOUR
            for output, reference in policy.label_references.items():
                metric = metric_by_output.get(output, output.value)
                candidates = index.get((valid, metric), ())
                if output == Output.WIND_DIRECTION and policy.calm_threshold_kmh:
                    moving = {
                        (row.provider, row.source_ref, row.station_id)
                        for row in index.get((valid, "wind_speed_kmh"), ())
                        if row.source_at == valid and row.value >= policy.calm_threshold_kmh
                    }
                    candidates = (
                        row
                        for row in candidates
                        if (row.provider, row.source_ref, row.station_id) in moving
                    )
                label = _pick(
                    (
                        row
                        for row in candidates
                        if row.source_at == valid and (row.provider, row.source_kind) == reference
                    ),
                    policy,
                )
                if label is not None:
                    result.append(
                        _target(city.city_id, origin, valid, horizon, output, label, policy)
                    )
    return result


def _target(city_id, origin, valid, horizon, output, label, policy):
    direction = output == Output.WIND_DIRECTION
    value = (
        float(label.value >= policy.rain_event_threshold_mm)
        if (output == Output.RAIN_PROBABILITY)
        else label.value
    )
    return {
        "city_id": city_id,
        "origin": origin,
        "valid_at": valid,
        "horizon_hours": horizon,
        "output": output.value,
        "value": value,
        "unit": ("event_0_or_1" if output == Output.RAIN_PROBABILITY else UNITS[label.metric]),
        "direction_sin": sin(radians(value)) if direction else None,
        "direction_cos": cos(radians(value)) if direction else None,
        "provider": label.provider,
        "source_kind": label.source_kind.value,
        "available_at": label.available_at,
        "schema_version": policy.schema_version,
    }
