import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest

from agentweather.data.historical_eda import feature_target_summary, historical_summary
from agentweather.data.quality import Measure
from agentweather.schemas.weather import SourceKind

START = datetime(2025, 10, 26, tzinfo=UTC)


def reference(hour, metric, value, *, city="london", provider="approved_era5"):
    at = START + timedelta(hours=hour)
    return Measure(
        city,
        at,
        at + timedelta(days=5),
        provider,
        "era5",
        SourceKind.REANALYSIS,
        metric,
        value,
    )


def report(records, *, city_id="london"):
    pytest.importorskip("pandas")
    pytest.importorskip("statsmodels")
    return historical_summary(
        records,
        city_id=city_id,
        timezone="Europe/London",
        start=START,
        end=START + timedelta(hours=48),
        dataset_version="test_eda",
        data_class="real",
    )


def test_utc_coverage_dst_missing_targets_and_wet_hour_patterns():
    records = [
        reference(hour, "precipitation_mm", (hour % 6) / 10) for hour in range(48) if hour != 12
    ]
    records += [reference(hour, "temperature_c", 12 + (hour % 9)) for hour in range(48)]
    summary = report(records)
    precipitation = summary["series"][summary["references_by_output"]["precipitation_mm"][0]]
    assert precipitation["statistics"]["count"] == 47
    assert precipitation["missing_hours"] == 1
    assert precipitation["wet_hours"] == {
        "threshold_mm": 0.1,
        "wet": 40,
        "dry": 7,
        "wet_fraction": 40 / 47,
    }
    assert precipitation["hours"][0].endswith("+00:00")
    clock_one = next(p for p in precipitation["patterns"]["hour"] if p["period"] == "1")
    assert clock_one["sample_count"] == 3
    assert "uv_index" in summary["missing_outputs"] and "aqi" in summary["missing_outputs"]
    assert summary["provenance"][0]["source_kind"] == "reanalysis"
    json.dumps(summary, allow_nan=False)


def test_circular_wind_and_aqi_series_are_separate():
    summary = report(
        [
            reference(0, "wind_direction_deg", 359),
            reference(1, "wind_direction_deg", 1),
            reference(0, "wind_speed_kmh", 9),
            reference(1, "wind_speed_kmh", 0),
            reference(0, "aqi_aqicn", 30),
            reference(0, "aqi_openweather", 2),
        ]
    )
    wind = summary["series"][summary["references_by_output"]["wind_direction_deg"][0]]
    assert min(abs(wind["statistics"]["mean"]), abs(360 - wind["statistics"]["mean"])) < 1e-6
    assert wind["statistics"]["median"] is None
    assert wind["wind_rose"]["N"] == 1
    assert set(summary["series"][k]["unit"] for k in summary["references_by_output"]["aqi"]) == {
        "aqicn_reported",
        "openweather_1_to_5",
    }


@pytest.mark.parametrize(
    "city,provider",
    [
        ("other-city", "approved"),
        ("london", "phase02b_synthetic"),
    ],
)
def test_eda_rejects_mixed_city_and_fixture_names(city, provider):
    with pytest.raises(ValueError, match="single city"):
        report([reference(0, "temperature_c", 10, city=city, provider=provider)])


def test_eda_base_bundle_with_no_approved_references():
    summary = report([])
    assert len(summary["missing_outputs"]) == 8
    assert summary["series"] == {}


def test_feature_target_summary_validates_provenance_and_checksum(tmp_path):
    pd = pytest.importorskip("pandas")
    times = [(START + timedelta(hours=hour)).isoformat() for hour in range(5)]
    features = pd.DataFrame(
        {
            "origin": times,
            "city_id": "london",
            "data_class": "real",
            "reference_id": "open_meteo_era5",
            "utc_hour": range(5),
            "unlisted_numeric_metadata": range(5),
        }
    )
    labels = pd.DataFrame(
        {
            "origin": times,
            "city_id": "london",
            "data_class": "real",
            "reference_id": "open_meteo_era5",
            "retrospective_split": "train",
            "horizon_hours": 24,
            "valid_at": [(START + timedelta(hours=24 + hour)).isoformat() for hour in range(5)],
            "output": "temperature_c",
            "value": range(5),
            "provider": "open_meteo",
            "source_kind": "reanalysis",
            "source_ref": "era5",
        }
    )
    checksums = {}
    for filename, frame in (("features.csv.gz", features), ("labels.csv.gz", labels)):
        path = tmp_path / filename
        frame.to_csv(path, index=False)
        checksums[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "city_id": "london",
        "dataset_version": "test",
        "data_class": "real",
        "checksums_sha256": checksums,
        "feature_names": ["utc_hour"],
        "reference": {"provider": "open_meteo", "kind": "reanalysis", "dataset": "era5"},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    summary = feature_target_summary(tmp_path, city_id="london", dataset_version="test")
    assert set(summary["outputs"]["temperature_c"]["correlations"]["value"]) == {"utc_hour"}
    assert summary["outputs"]["temperature_c"]["correlations"]["value"][
        "utc_hour"
    ] == pytest.approx(1.0)
    features["data_class"] = "synthetic"
    features.to_csv(tmp_path / "features.csv.gz", index=False)
    with pytest.raises(ValueError, match="checksum"):
        feature_target_summary(tmp_path, city_id="london", dataset_version="test")
    path = tmp_path / "features.csv.gz"
    checksums["features.csv.gz"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        feature_target_summary(tmp_path, city_id="london", dataset_version="test")
