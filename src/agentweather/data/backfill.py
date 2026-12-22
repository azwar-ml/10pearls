"""Bounded ERA5 collection with source-licensed, city-scoped local checkpoints."""

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import fields
from datetime import UTC, date, datetime, time, timedelta
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from agentweather.core.http import ProviderError
from agentweather.data.quality import Measure, PipelinePolicy, normalize
from agentweather.data.sources.records import SourceRecord, aware_utc
from agentweather.schemas.cities import City, CityId, Location, is_synthetic_city
from agentweather.schemas.time import UtcTimestamp
from agentweather.schemas.weather import Output, SourceKind

Dataset = Literal["open_meteo_era5"]
SOURCE = "open_meteo_era5"
NATIVE_RANGES = {
    "temperature_c": (-100, 70),
    "precipitation_mm": (0, 500),
    "humidity_pct": (0, 100),
    "wind_speed_kmh": (0, 450),
    "wind_direction_deg": (0, 360),
    "pressure_hpa": (300, 1150),
    "cloud_pct": (0, 100),
}
_MEASURE_FIELDS = frozenset(field.name for field in fields(Measure))
_CITY_ID = TypeAdapter(CityId)
REFERENCES = (
    Output.TEMPERATURE,
    Output.PRECIPITATION,
    Output.RAIN_PROBABILITY,
    Output.HUMIDITY,
    Output.WIND_SPEED,
    Output.WIND_DIRECTION,
)


class HistoricalSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    availability_days: int = Field(ge=100, le=365)
    license_url: Literal["https://creativecommons.org/licenses/by/4.0/"]
    terms_url: Literal["https://open-meteo.com/en/terms"]
    local_approval: str | None
    cloud_approval: str | None

    def require_local(self) -> str:
        if not self.local_approval or not self.local_approval.strip():
            raise ValueError("historical local retention is unapproved")
        return self.local_approval


class HistoricalPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    chunk_days: int = Field(ge=1, le=14)
    concurrency: int = Field(ge=1, le=4)
    max_requests: int = Field(ge=1, le=100)
    max_days: int = Field(ge=1, le=365)
    sources: dict[Dataset, HistoricalSource]
    cities: dict[str, Location]

    def pipeline(self, base: PipelinePolicy) -> PipelinePolicy:
        return PipelinePolicy.model_validate(
            base.model_dump()
            | {
                "retention": {"open_meteo": self.sources[SOURCE].require_local()},
                "priority": ("open_meteo",),
                "feature_kinds": {SourceKind.REANALYSIS},
                "allow_reanalysis_precipitation": True,
                "calendar_only_origins": True,
                "calm_threshold_kmh": 0.5,
                "label_references": {
                    output: ("open_meteo", SourceKind.REANALYSIS) for output in REFERENCES
                },
            }
        )

    def select_cities(self, selectors: Iterable[str]) -> tuple[Location, ...]:
        by_id = {city.city_id: city for city in self.cities.values()}
        result = {}
        for selector in selectors:
            city = self.cities.get(selector.lower()) or by_id.get(selector)
            if city is None or is_synthetic_city(city.city_id):
                raise ValueError("unknown or reserved historical city")
            result[city.city_id] = city
        if not 1 <= len(result) <= 3:
            raise ValueError("select between one and three historical cities")
        return tuple(result.values())


def read_historical_policy(config_dir: Path) -> HistoricalPolicy:
    raw = yaml.safe_load((config_dir / "historical.yaml").read_text(encoding="utf-8"))
    return HistoricalPolicy.model_validate(raw)


class StageMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    data_class: Literal["real"]
    dataset: Dataset
    city: Location
    source: HistoricalSource


class StagedChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    data_class: Literal["real"]
    dataset: Dataset
    city_id: CityId
    start: UtcTimestamp
    end: UtcTimestamp
    downloaded_at: UtcTimestamp
    records_fetched: int = Field(ge=0)
    measures: list[Measure]
    quality: dict[str, int]

    @field_validator("measures", mode="before")
    @classmethod
    def _validate_measure_schema(cls, measures):
        if not isinstance(measures, list):
            return measures
        for item in measures:
            if isinstance(item, dict) and (
                item.keys() - _MEASURE_FIELDS or type(item.get("value")) not in (float, int)
            ):
                raise ValueError("invalid nested historical measure schema")
        return measures

    @model_validator(mode="after")
    def _validate_records(self):
        if is_synthetic_city(self.city_id) or not self.start < self.end <= self.downloaded_at:
            raise ValueError("invalid historical chunk identity or dates")
        if any(
            row.city_id != self.city_id
            or row.source_kind != SourceKind.REANALYSIS
            or row.provider != "open_meteo"
            or row.source_ref != "era5"
            or not row.attribution
            or not _valid_value(row)
            or row.provider_at != row.source_at
            or row.source_at.utcoffset() != timedelta(0)
            or row.available_at.utcoffset() != timedelta(0)
            or row.hour != row.source_at
            or not self.start <= row.source_at < self.end
            or not row.source_at <= row.available_at <= self.downloaded_at
            for row in self.measures
        ):
            raise ValueError("invalid historical measurement provenance")
        if len({row.identity for row in self.measures}) != len(self.measures):
            raise ValueError("duplicate historical identities in checkpoint")
        return self

    @property
    def summary(self) -> dict:
        expected = int((self.end - self.start).total_seconds() // 3600)
        covered = {item.hour for item in self.measures}
        return {
            "city_id": self.city_id,
            "start": self.start.isoformat(),
            "end_exclusive": self.end.isoformat(),
            "expected_hours": expected,
            "covered_hours": len(covered),
            "missing_hours": [
                (self.start + timedelta(hours=index)).isoformat()
                for index in range(expected)
                if self.start + timedelta(hours=index) not in covered
            ],
            "records_fetched": self.records_fetched,
            "normalized_measurements": len(self.measures),
            "counts_by_metric": {
                metric: sum(1 for row in self.measures if row.metric == metric)
                for metric in sorted(NATIVE_RANGES)
            },
            "quality": self.quality,
        }

    @property
    def complete(self) -> bool:
        return len({item.hour for item in self.measures}) == (self.end - self.start) / timedelta(
            hours=1
        )


def _valid_value(row: Measure) -> bool:
    if row.metric not in NATIVE_RANGES or not isfinite(row.value):
        return False
    low, high = NATIVE_RANGES[row.metric]
    return (
        low <= row.value <= high
        and (row.metric != "wind_direction_deg" or row.value < high)
        and row.interval_hours == (1 if row.metric == "precipitation_mm" else None)
    )


def chunk_days(start: date, end: date, size: int) -> Iterable[tuple[datetime, datetime]]:
    if start >= end or not 1 <= size <= 14:
        raise ValueError("expected positive exclusive backfill range and a valid chunk size")
    first = datetime.combine(start, time.min, UTC)
    last = datetime.combine(end, time.min, UTC)
    step = timedelta(days=size)
    while first < last:
        stop = min(first + step, last)
        yield first, stop
        first = stop


def checkpoint_path(staging: Path, city_id: str, first: datetime, stop: datetime) -> Path:
    return staging / city_id / f"{first.date()}_{stop.date()}.json"


def _metadata_path(staging: Path, city_id: str) -> Path:
    if is_synthetic_city(_CITY_ID.validate_python(city_id)):
        raise ValueError("invalid or reserved historical city")
    return staging / city_id / "metadata.json"


def read_stage_metadata(staging: Path, city_id: str) -> StageMetadata:
    metadata = StageMetadata.model_validate_json(
        _metadata_path(staging, city_id).read_text(encoding="utf-8")
    )
    if metadata.city.city_id != city_id:
        raise ValueError("stage city does not match requested city")
    metadata.source.require_local()
    return metadata


def read_stage_city(staging: Path, city_id: str) -> Location:
    return read_stage_metadata(staging, city_id).city


def _validate_chunk(chunk: StagedChunk, metadata: StageMetadata) -> None:
    lag = timedelta(days=metadata.source.availability_days)
    if (
        chunk.city_id != metadata.city.city_id
        or chunk.dataset != metadata.dataset
        or chunk.start.time() != time.min
        or chunk.end.time() != time.min
        or chunk.end - chunk.start > timedelta(days=14)
        or any(row.available_at != row.source_at + lag for row in chunk.measures)
    ):
        raise ValueError("checkpoint dataset, city, or availability mismatch")


def _merge(prior: Iterable[Measure], update: Iterable[Measure]) -> list[Measure]:
    merged = {row.identity: row for row in prior}
    for row in update:
        existing = merged.setdefault(row.identity, row)
        if existing != row:
            raise ValueError("conflicting duplicate historical measurement")
    return sorted(merged.values(), key=lambda row: row.identity)


def _checkpoints(staging: Path, metadata: StageMetadata) -> list[StagedChunk]:
    city_id = metadata.city.city_id
    paths = sorted(
        path
        for path in _metadata_path(staging, city_id).parent.glob("*.json")
        if path.name != "metadata.json"
    )
    checkpoints: list[StagedChunk] = []
    for path in paths:
        chunk = StagedChunk.model_validate_json(path.read_text(encoding="utf-8"))
        _validate_chunk(chunk, metadata)
        if path != checkpoint_path(staging, city_id, chunk.start, chunk.end):
            raise ValueError("historical chunk filename does not match the interval")
        if checkpoints and chunk.start < checkpoints[-1].end:
            raise ValueError("overlapping historical checkpoints")
        checkpoints.append(chunk)
    return checkpoints


def load_staged(staging: Path, city_id: str) -> list[Measure]:
    """Read only validated native-hour measurements for one real city and dataset."""
    metadata = read_stage_metadata(staging, city_id)
    checkpoints = _checkpoints(staging, metadata)
    if not checkpoints:
        raise ValueError("no staged historical checkpoints")
    rows = [row for chunk in checkpoints for row in chunk.measures]
    if not rows:
        raise ValueError("no validated historical measurements")
    return _merge([], rows)


def _plan(
    start: datetime,
    end: datetime,
    size: int,
    checkpoints: Iterable[StagedChunk],
):
    cursor = start
    for checkpoint in checkpoints:
        left = max(start, checkpoint.start)
        right = min(end, checkpoint.end)
        if left >= right:
            continue
        if cursor < left:
            for first, stop in chunk_days(cursor.date(), left.date(), size):
                yield first, stop, None
        yield left, right, checkpoint
        cursor = right
    if cursor < end:
        for first, stop in chunk_days(cursor.date(), end.date(), size):
            yield first, stop, None


def _subwindow(chunk: StagedChunk, first: datetime, stop: datetime) -> StagedChunk:
    if (first, stop) == (chunk.start, chunk.end):
        return chunk
    return chunk.model_copy(
        update={
            "start": first,
            "end": stop,
            "records_fetched": 0,
            "measures": [row for row in chunk.measures if first <= row.hour < stop],
            "quality": {},
        }
    )


def _write(path: Path, document: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".partial"
    ) as handle:
        temporary = Path(handle.name)
        handle.write(document.model_dump_json())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def backfill(
    settings: HistoricalPolicy,
    pipeline: PipelinePolicy,
    *,
    cities: tuple[Location, ...],
    datasets: tuple[Dataset, ...],
    start: date,
    end: date,
    fetch: Callable[[City, datetime, datetime], list[SourceRecord]],
    staging: Path | None = None,
    resume: bool = False,
    now: Callable[[], datetime] | None = None,
) -> list[dict]:
    if (
        datasets != (SOURCE,)
        or not cities
        or len(cities) > 3
        or len({city.city_id for city in cities}) != len(cities)
        or (end - start).days > settings.max_days
    ):
        raise ValueError("unsupported historical dataset, city selection, or window")
    clock = now if now is not None else lambda: datetime.now(UTC)
    source = settings.sources[SOURCE]
    pipeline = settings.pipeline(pipeline)
    if start >= end:
        raise ValueError("expected an end date after the start date")
    first_day = datetime.combine(start, time.min, UTC)
    end_day = datetime.combine(end, time.min, UTC)
    lag = timedelta(days=source.availability_days)
    if end_day + lag > aware_utc(clock()):
        raise ValueError("historical range includes dates within nominal release lag")
    jobs = []
    for city in cities:
        if is_synthetic_city(city.city_id):
            raise ValueError("synthetic cities cannot be collected")
        metadata = StageMetadata(data_class="real", dataset=SOURCE, city=city, source=source)
        checkpoints = []
        if staging is not None:
            path = _metadata_path(staging, city.city_id)
            if path.exists():
                if not resume or read_stage_metadata(staging, city.city_id) != metadata:
                    raise ValueError(
                        "staging exists; resume requires identical city and source policy"
                    )
                checkpoints = _checkpoints(staging, metadata)
            else:
                _write(path, metadata)
        jobs.extend(
            (metadata, first, stop, prior)
            for first, stop, prior in _plan(first_day, end_day, settings.chunk_days, checkpoints)
        )

    def collect(job):
        metadata, first, stop, prior = job
        city = metadata.city
        if prior is not None:
            cached = _subwindow(prior, first, stop)
            if cached.complete:
                return cached.summary | {"status": "resumed", "downloaded_this_run": 0}

        try:
            raw = fetch(city.as_city(), first, stop)
        except ProviderError as error:
            return {
                "city_id": city.city_id,
                "start": first.isoformat(),
                "end_exclusive": stop.isoformat(),
                "status": "failed",
                "reason": error.category.value,
                "downloaded_this_run": 0,
            }
        if any(
            row.city_id != city.city_id
            or row.provider != "open_meteo"
            or row.source_ref != "era5"
            or row.source_kind != SourceKind.REANALYSIS
            or not first <= row.valid_at < stop
            or row.valid_at != row.source_at
            for row in raw
        ):
            raise ValueError("source returned wrong city, interval, or provenance")
        as_of = aware_utc(clock())
        measures, quality = normalize(
            raw,
            city_id=city.city_id,
            as_of=as_of,
            policy=pipeline,
            live=False,
            availability=lambda row: row.source_at + lag,
        )
        if any(reason == "source_conflict" for _, _, reason in quality):
            raise ValueError("provider returned conflicting duplicate data")
        chunk = StagedChunk(
            data_class="real",
            dataset=SOURCE,
            city_id=city.city_id,
            start=prior.start if prior else first,
            end=prior.end if prior else stop,
            downloaded_at=max((item.retrieved_at for item in raw), default=as_of),
            records_fetched=len(raw),
            measures=_merge(prior.measures if prior else (), measures),
            quality={"/".join(key): count for key, count in sorted(quality.items())},
        )
        _validate_chunk(chunk, metadata)
        if staging is not None:
            path = checkpoint_path(staging, city.city_id, chunk.start, chunk.end)
            _write(path, chunk)
        requested = _subwindow(chunk, first, stop)
        return requested.summary | {
            "status": "complete" if requested.complete else "partial",
            "downloaded_this_run": len(raw),
        }

    with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
        futures = [pool.submit(copy_context().run, collect, job) for job in jobs]
        return [future.result() for future in futures]
