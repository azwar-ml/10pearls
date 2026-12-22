from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from subprocess import run
from sys import executable

import httpx
import pytest
from pydantic import ValidationError

from agentweather.core.http import ErrorCategory, JsonTransport, ProviderError
from agentweather.data.backfill import (
    SOURCE,
    backfill,
    chunk_days,
    load_staged,
    read_historical_policy,
)
from agentweather.data.quality import read_pipeline_policy
from agentweather.data.sources.open_meteo import OpenMeteo
from agentweather.data.sources.records import SourceRecord
from agentweather.schemas.weather import SourceKind

START = date(2025, 1, 1)
END = date(2025, 1, 2)
NOW = datetime(2026, 1, 1, tzinfo=UTC)


def source_row(city, stamp, *, kind=SourceKind.REANALYSIS):
    return SourceRecord(
        city_id=city.city_id,
        provider="open_meteo",
        source_ref="era5",
        source_kind=kind,
        source_at=stamp,
        valid_at=stamp,
        retrieved_at=NOW,
        temperature_c=20,
        precipitation_mm=0,
        precipitation_interval_hours=1,
        attribution=["fixture exercised as mock provider data under test"],
    )


def test_chunk_days_terminate_at_exclusive_end():
    windows = tuple(chunk_days(START, date(2025, 2, 1), 14))
    assert [(end - start).days for start, end in windows] == [14, 14, 3]
    assert windows[0][0].tzinfo is UTC
    assert windows[1][0] == windows[0][1]
    assert windows[-1][1].date() == date(2025, 2, 1)


def test_partial_checkpoint_recovery_and_duplicate_replay(tmp_path):
    settings = read_historical_policy(Path("configs"))
    pipeline = read_pipeline_policy(Path("configs"))
    (lahore,) = settings.select_cities(("Lahore",))
    attempts = []

    def fetch(city, start, _end):
        hours = list(range(24))
        if not attempts:
            hours.remove(1)
        attempts.append(city.city_id)
        items = [source_row(city, start + timedelta(hours=hour)) for hour in hours]
        return items + items[:1]

    def run(*, resume=False):
        (summary,) = backfill(
            settings,
            pipeline,
            cities=(lahore,),
            datasets=(SOURCE,),
            start=START,
            end=END,
            fetch=fetch,
            staging=tmp_path,
            resume=resume,
            now=lambda: NOW,
        )
        return summary

    partial = run()
    assert partial["status"] == "partial"
    assert partial["missing_hours"] == ["2025-01-01T01:00:00+00:00"]
    assert partial["normalized_measurements"] == 46
    with pytest.raises(ValueError, match="resume"):
        run()
    completed = run(resume=True)
    assert completed["status"] == "complete"
    assert completed["normalized_measurements"] == 48
    assert run(resume=True)["downloaded_this_run"] == 0
    assert len(attempts) == 2
    measurements = load_staged(tmp_path, lahore.city_id)
    assert len(measurements) == 48
    assert all(
        item.available_at == item.source_at + timedelta(days=100)
        and item.source_kind == SourceKind.REANALYSIS
        for item in measurements
    )


def test_denied_retention_stops_before_fetch(tmp_path):
    settings = read_historical_policy(Path("configs"))
    settings.sources[SOURCE].local_approval = None
    fetched = []
    with pytest.raises(ValueError, match="retention"):
        backfill(
            settings,
            read_pipeline_policy(Path("configs")),
            cities=settings.select_cities(("lahore",)),
            datasets=(SOURCE,),
            start=START,
            end=END,
            fetch=lambda *args: fetched.append(args),
            staging=tmp_path,
            now=lambda: NOW,
        )
    assert not fetched and not list(tmp_path.iterdir())


def test_multi_city_failures_do_not_pollute_other_city(tmp_path):
    settings = read_historical_policy(Path("configs"))
    lahore, london = settings.select_cities(("lahore", "london"))

    def fetch(city, start, _end):
        if city.city_id == london.city_id:
            raise ProviderError(ErrorCategory.TIMEOUT)
        return [source_row(city, start)]

    summaries = backfill(
        settings,
        read_pipeline_policy(Path("configs")),
        cities=(lahore, london),
        datasets=(SOURCE,),
        start=START,
        end=END,
        fetch=fetch,
        staging=tmp_path,
        now=lambda: NOW,
    )
    assert summaries[1]["reason"] == "timeout"
    assert {row.city_id for row in load_staged(tmp_path, lahore.city_id)} == {lahore.city_id}
    with pytest.raises(ValueError, match="no staged"):
        load_staged(tmp_path, london.city_id)


def test_forecast_cannot_enter_stage(tmp_path):
    settings = read_historical_policy(Path("configs"))
    with pytest.raises(ValueError, match="wrong city, interval, or provenance"):
        backfill(
            settings,
            read_pipeline_policy(Path("configs")),
            cities=settings.select_cities(("lahore",)),
            datasets=(SOURCE,),
            start=START,
            end=END,
            fetch=lambda city, start, _: [
                source_row(city, start, kind=SourceKind.EXTERNAL_FORECAST)
            ],
            staging=tmp_path,
            now=lambda: NOW,
        )
    assert not list(tmp_path.glob("*/*_*.json"))


@pytest.mark.parametrize("classification", ["synthetic", "unknown", None])
def test_staged_provenance_required_on_read(tmp_path, classification):
    from json import dumps, loads

    settings = read_historical_policy(Path("configs"))
    (lahore,) = settings.select_cities(("lahore",))
    backfill(
        settings,
        read_pipeline_policy(Path("configs")),
        cities=(lahore,),
        datasets=(SOURCE,),
        start=START,
        end=END,
        fetch=lambda city, start, _: [source_row(city, start)],
        staging=tmp_path,
        now=lambda: NOW,
    )
    (checkpoint,) = tmp_path.glob("*/*_*.json")
    document = loads(checkpoint.read_text(encoding="utf-8"))
    document["data_class"] = classification
    checkpoint.write_text(dumps(document), encoding="utf-8")
    with pytest.raises(ValidationError, match="data_class"):
        load_staged(tmp_path, lahore.city_id)


def test_overlapping_resume_fetches_only_uncovered_ranges(tmp_path):
    settings = read_historical_policy(Path("configs"))
    pipeline = read_pipeline_policy(Path("configs"))
    (lahore,) = settings.select_cities(("lahore",))
    fetched = []

    def fetch(city, start, end):
        fetched.append((start.date(), end.date()))
        return [
            source_row(city, start + timedelta(hours=index))
            for index in range((end - start) // timedelta(hours=1))
        ]

    for first, last, resume in (
        (date(2025, 1, 1), date(2025, 1, 3), False),
        (date(2025, 1, 2), date(2025, 1, 4), True),
    ):
        backfill(
            settings,
            pipeline,
            cities=(lahore,),
            datasets=(SOURCE,),
            start=first,
            end=last,
            fetch=fetch,
            staging=tmp_path,
            resume=resume,
            now=lambda: NOW,
        )
    assert fetched == [
        (date(2025, 1, 1), date(2025, 1, 3)),
        (date(2025, 1, 3), date(2025, 1, 4)),
    ]
    assert len(load_staged(tmp_path, lahore.city_id)) == 3 * 24 * 2


@pytest.mark.parametrize(
    "grid",
    [
        {"latitude": 51.5, "longitude": -0.125, "utc_offset_seconds": 0},
        {"latitude": 31.5, "longitude": 74.25, "utc_offset_seconds": 18000},
        {"latitude": 31.5, "longitude": 74.25},
    ],
)
def test_era5_rejects_wrong_grid_or_timezone(grid):
    settings = read_historical_policy(Path("configs"))
    (lahore,) = settings.select_cities(("lahore",))
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=grid))
    ) as client:
        archive = OpenMeteo(JsonTransport(client))
        first, last = next(iter(chunk_days(START, END, 1)))
        with pytest.raises(ProviderError) as error:
            archive.era5_history(lahore.as_city(), start=first, end=last)
    assert error.value.category == ErrorCategory.INVALID_RESPONSE


def test_cloud_persistence_cli_is_blocked_before_network():
    completed = run(
        [
            executable,
            "scripts/backfill.py",
            "--city",
            "lahore",
            "--start",
            "2025-01-01",
            "--end",
            "2025-01-02",
            "--persist-cloud",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 2
    assert "approved isolated tables and verified quota" in completed.stderr
