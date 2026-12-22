from dataclasses import replace
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pandas as pd
import pytest

from agentweather.data.datasets import training_rows
from agentweather.data.feature_pipeline import feature_rows
from agentweather.data.quality import HOUR, Measure, PipelinePolicy
from agentweather.data.training_dataset import (
    build_dataset,
    fit_preprocessing,
    sequence_inputs,
    write_dataset,
)
from agentweather.schemas.cities import City
from agentweather.schemas.weather import Output, SourceKind
from agentweather.storage.phase03_schema import (
    APPROVED_CITY_IDS,
    REAL_VIEWS,
    real_view_query,
    validate_classified_rows,
)

START = datetime(2025, 1, 1, tzinfo=UTC)
END = START + timedelta(days=10)
AS_OF = END + timedelta(days=101)
CITY = City(
    city_id="lahore",
    name="Lahore",
    country_code="PK",
    timezone="Asia/Karachi",
    latitude=31.52,
    longitude=74.35,
)
POLICY = PipelinePolicy(
    retention={"open_meteo": "mock permitted data"},
    feature_kinds={SourceKind.REANALYSIS},
    allow_reanalysis_precipitation=True,
    calm_threshold_kmh=0.5,
    calendar_only_origins=True,
    label_references={
        output: ("open_meteo", SourceKind.REANALYSIS)
        for output in (Output.PRECIPITATION, Output.RAIN_PROBABILITY, Output.WIND_DIRECTION)
    },
)


def measurement(hour, metric="precipitation_mm", value=0.2):
    stamp = START + hour * HOUR
    return Measure(
        city_id=CITY.city_id,
        source_at=stamp,
        available_at=stamp + timedelta(days=100),
        provider="open_meteo",
        source_ref="era5",
        source_kind=SourceKind.REANALYSIS,
        metric=metric,
        value=value,
        attribution=("mock attribution",),
    )


def test_exact_labels_purge_calm_inference_and_cutoffs(tmp_path):
    records = [
        measurement(hour, metric, value)
        for hour in range(240)
        for metric, value in (
            ("precipitation_mm", 0.2 if hour % 2 else 0),
            ("wind_speed_kmh", 0.1 if hour % 2 else 2),
            ("wind_direction_deg", 90),
        )
    ]
    dataset = build_dataset(CITY, records, start=START, end=END, as_of=AS_OF, policy=POLICY)
    targets = dataset.labels
    assert len(dataset.features) == 240
    assert "precipitation_mm" not in dataset.features
    assert targets["origin"].max() < END - 24 * HOUR
    assert set(targets["horizon_hours"]) == set(range(1, 25))
    assert set(targets.loc[targets["output"].eq(Output.RAIN_PROBABILITY), "value"]) == {0, 1}
    direction = targets.loc[targets["output"].eq(Output.WIND_DIRECTION)]
    assert direction["valid_at"].dt.hour.mod(2).eq(0).all()
    assert direction["direction_sin"].eq(1).all()
    assert not targets["output"].isin([Output.AQI, Output.UV]).any()
    for split in dataset.splits:
        assigned = targets.loc[targets["split"].eq(split.name)]
        assert assigned["valid_at"].lt(split.end).all()
        assert assigned["origin"].add(24 * HOUR).lt(split.end).all()
    assert not dataset.supervised("train", Output.RAIN_PROBABILITY, 24)["label_available"].any()
    assert dataset.supervised("train", Output.RAIN_PROBABILITY, 24, retrospective=True)[
        "label_available"
    ].all()
    assert not dataset.supervised("train", Output.RAIN_PROBABILITY, 24, labels_known_at=END)[
        "label_available"
    ].any()
    path, manifest = write_dataset(dataset, records, tmp_path, "test", as_of=AS_OF)
    assert path.is_dir() and len(manifest["checksums_sha256"]) == 3
    assert manifest["feature_rows"] == 240 and manifest["target_rows"] == len(targets)
    assert write_dataset(dataset, records, tmp_path, "test", as_of=AS_OF)[1] == manifest


def test_phase02_lag_uses_only_already_published_hour():
    origin = START + 168 * HOUR
    ready = replace(measurement(0, "temperature_c", 21), available_at=START + 144 * HOUR)
    future = replace(measurement(1, "temperature_c", 99), available_at=origin + HOUR)
    policy = POLICY.model_copy(update={"feature_presence_hours": 169})
    selected = {
        row["feature"]: row["value"]
        for row in feature_rows(CITY, [ready, future], start=origin, end=origin, policy=policy)
    }
    assert selected["temperature_c_lag_168h"] == 21
    assert "temperature_c" not in selected and 99 not in selected.values()


def test_provenance_rejects_mixed_source_and_fixture_rows():
    approved = measurement(2)
    for unexpected in (
        replace(approved, city_id="phase02b-synthetic-lahore"),
        replace(approved, provider="phase02b_synthetic"),
        replace(approved, source_kind=SourceKind.EXTERNAL_FORECAST),
        replace(approved, source_ref="a_different_archive"),
        replace(approved, attribution=()),
    ):
        with pytest.raises(ValueError, match="provenance"):
            build_dataset(
                CITY, [approved, unexpected], start=START, end=END, as_of=AS_OF, policy=POLICY
            )
    clean = {
        "city_id": APPROVED_CITY_IDS[0],
        "data_class": "real",
        "reference_id": "open_meteo_era5",
        "dataset_version": "fixed",
    }
    assert validate_classified_rows([clean], city_id=clean["city_id"], dataset_version="fixed") == [
        clean
    ]
    for override in (
        {"city_id": "phase02c-synthetic-lahore"},
        {"data_class": "synthetic"},
        {"data_class": None},
        {"reference_id": "archived_forecast"},
    ):
        with pytest.raises(ValueError, match="mixed"):
            validate_classified_rows(
                [clean, clean | override], city_id=clean["city_id"], dataset_version="fixed"
            )


def test_server_view_proposal_adds_positive_filters_without_creating_resource():
    for spec in REAL_VIEWS:
        group = MagicMock()
        group.name, group.version = spec.table.name, spec.table.version
        fields = {field: MagicMock() for field in ("data_class", "reference_id", "city_id")}
        group.__getitem__.side_effect = fields.__getitem__
        real_view_query(spec, group)
        group.__getitem__.assert_any_call("data_class")
        group.__getitem__.assert_any_call("reference_id")
        group.select.return_value.filter.assert_called_once()
        group.select.return_value.filter.return_value.filter.assert_called_once()
        fields["city_id"].isin.assert_called_once_with(list(APPROVED_CITY_IDS))
        assert "dataset_version" in spec.table.keys
        assert spec.version == 2


def test_preprocessing_fit_uses_training_only_and_sequences_refuse_gaps():
    records = [measurement(2)]
    dataset = build_dataset(CITY, records, start=START, end=END, as_of=AS_OF, policy=POLICY)
    split = dataset.splits[0]
    mask = split.origin_mask(dataset.features["origin"])
    dataset.features["probe"] = 6000
    dataset.features.loc[mask, "probe"] = pd.RangeIndex(int(mask.sum())).to_numpy()
    stats = fit_preprocessing(dataset)
    assert stats.loc["probe", "mean"] < 100
    train = dataset.features.loc[mask].drop(index=1)
    ends, sequence = sequence_inputs(train, stats, length=2)
    assert ends.min() == START + 3 * HOUR
    assert sequence.shape == (len(ends), 2, len(stats))


def test_export_and_legacy_reader_reject_synthetic_rows_with_a_real_city(tmp_path):
    records = [measurement(2)]
    built = build_dataset(CITY, records, start=START, end=END, as_of=AS_OF, policy=POLICY)
    built.features.loc[0, "data_class"] = "synthetic"
    with pytest.raises(ValueError, match="mixed"):
        write_dataset(built, records, tmp_path, "fixture", as_of=AS_OF)
    built.features["data_class"] = built.features["data_class"].astype("string")
    built.features.loc[0, "data_class"] = pd.NA
    with pytest.raises(ValueError, match="mixed"):
        write_dataset(built, records, tmp_path, "fixture", as_of=AS_OF)
    origin = int(START.timestamp() * 1000)
    feature = {"city_id": CITY.city_id, "origin": origin, "feature": "utc_hour", "value": 0}
    label = {
        "city_id": CITY.city_id,
        "origin": origin,
        "output": Output.TEMPERATURE.value,
        "horizon_hours": 24,
        "valid_at": origin + 86_400_000,
        "available_at": origin + 86_400_000,
        "value": 21,
    }
    for features, labels in (
        ([feature | {"data_class": "synthetic"}], [label]),
        ([feature], [label | {"data_class": "synthetic"}]),
    ):
        with pytest.raises(ValueError, match="non-real"):
            training_rows(
                features,
                labels,
                city_id=CITY.city_id,
                output=Output.TEMPERATURE,
                horizon=24,
                split_end=END,
                policy=POLICY,
            )
