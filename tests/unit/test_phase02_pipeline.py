"""Deterministic Phase 02 fixtures, with no calls to providers or Hopsworks."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from agentweather.core.http import ErrorCategory, ProviderError
from agentweather.data.datasets import latest_inputs, training_rows
from agentweather.data.feature_pipeline import feature_rows, fit_seasonal, target_rows
from agentweather.data.hourly_pipeline import HourlyPipeline, Source
from agentweather.data.quality import HOUR, Measure, PipelinePolicy, epoch, floor_hour, normalize
from agentweather.data.sources.records import SourceRecord
from agentweather.locations.persistent_registry import PersistentCityRegistry
from agentweather.schemas.cities import Location
from agentweather.schemas.weather import Output, SourceKind
from agentweather.storage.feature_store import MemoryStore
from agentweather.storage.phase02_schema import FAILURES, FEATURES, OBSERVATIONS, RUNS

ORIGIN = datetime(2025, 11, 2, 6, tzinfo=UTC)
A = Location(
    city_id="new-york",
    city_name="New York",
    country_code="US",
    latitude=40.71,
    longitude=-74,
    timezone="America/New_York",
)
B = Location(
    city_id="lahore",
    city_name="Lahore",
    country_code="PK",
    latitude=31.52,
    longitude=74.35,
    timezone="Asia/Karachi",
)
POLICY = PipelinePolicy(
    retention={"openweather": "offline fixture", "aqicn": "offline fixture"},
    max_forward_fill_hours=0,
    label_delay_hours=0,
)


def sample(
    city=A,
    stamp=ORIGIN,
    metric="temperature_c",
    value=20,
    available=None,
    provider="openweather",
    kind=SourceKind.MODEL_ESTIMATE,
):
    return Measure(
        city.city_id, stamp, available or stamp, provider, "fixture", kind, metric, value
    )


def source(city=A, stamp=ORIGIN, *, provider="openweather", **values):
    return SourceRecord(
        city_id=city.city_id,
        provider=provider,
        source_ref="fixture",
        source_kind=SourceKind.MODEL_ESTIMATE,
        source_at=stamp,
        valid_at=stamp,
        retrieved_at=stamp,
        **values,
    )


def at(rows, feature, *, origin=ORIGIN):
    return next(
        (row["value"] for row in rows if row["feature"] == feature and row["origin"] == origin),
        None,
    )


def test_registry_persists_limits_and_isolates():
    store = MemoryStore()
    registry = PersistentCityRegistry(store, 1)
    initial = registry.register(A)
    registry.register(B)
    assert registry.register(A) == initial
    registry.set_active(A.city_id, True)
    restored = PersistentCityRegistry(store, 1)
    assert restored.list_active()[0].city_id == A.city_id
    with pytest.raises(ValueError, match="limit"):
        restored.set_active(B.city_id, True)
    restored.set_active(A.city_id, False)
    restored.set_active(B.city_id, True)
    restored.set_source_capabilities(B.city_id, {"aqicn": "unavailable"})
    assert not restored.get(A.city_id).source_capabilities
    assert restored.get(B.city_id).source_capabilities == {"aqicn": "unavailable"}


def test_retention_and_precipitation_units():
    approved = PipelinePolicy(retention={"openweather": "offline fixture"})
    rows, quality = normalize(
        [
            source(temperature_c=20, precipitation_mm=5, precipitation_interval_hours=3),
            source(provider="aqicn", temperature_c=90),
            source(city=B, temperature_c=50),
        ],
        city_id=A.city_id,
        as_of=ORIGIN,
        policy=approved,
        live=True,
    )
    assert [(row.metric, row.value) for row in rows] == [("temperature_c", 20)]
    assert quality["openweather", "precipitation_mm", "unsupported_interval"] == 1
    assert quality["aqicn", "record", "retention_unapproved"] == 1
    assert quality["openweather", "record", "wrong_city"] == 1


def test_alignment_lags_rolling_and_fold():
    records = [sample(stamp=ORIGIN - HOUR * offset, value=20 - offset) for offset in range(169)]
    records += [sample(B, value=999), sample(stamp=ORIGIN, value=100, available=ORIGIN + HOUR)]
    rows = feature_rows(A.as_city(), records, start=ORIGIN - HOUR, end=ORIGIN, policy=POLICY)
    assert at(rows, "temperature_c") == 20
    for lag in POLICY.lags_hours:
        assert at(rows, f"temperature_c_lag_{lag}h") == 20 - lag
    assert at(rows, "temperature_c_mean_3h") == 19
    assert at(rows, "temperature_c_std_3h") == pytest.approx((2 / 3) ** 0.5)
    assert at(rows, "temperature_c_max_72h") == 20
    assert at(rows, "local_hour", origin=ORIGIN - HOUR) == at(rows, "local_hour") == 1
    assert at(rows, "local_fold", origin=ORIGIN - HOUR) == 0
    assert at(rows, "local_fold") == 1


def test_gaps_late_data_and_fill_limits():
    policy = POLICY.model_copy(update={"max_forward_fill_hours": 1})
    records = [
        sample(stamp=ORIGIN - HOUR * 2, value=14),
        sample(stamp=ORIGIN, value=99, available=ORIGIN + HOUR),
        sample(stamp=ORIGIN - HOUR, metric="precipitation_mm", value=1),
    ]
    rows = feature_rows(A.as_city(), records, start=ORIGIN - HOUR, end=ORIGIN, policy=policy)
    assert at(rows, "temperature_c", origin=ORIGIN - HOUR) == 14
    assert at(rows, "temperature_c") is None
    assert at(rows, "temperature_c_missing") == 1
    assert at(rows, "temperature_c_mean_3h") is None
    assert at(rows, "precipitation_mm") is None
    assert at(rows, "precipitation_mm_lag_1h") == 1


def test_aqi_scales_and_priority():
    records = [
        sample(metric="aqi_openweather", value=5),
        sample(
            metric="aqi_aqicn", value=156, provider="aqicn", kind=SourceKind.STATION_MEASUREMENT
        ),
        sample(value=30, provider="aqicn"),
        sample(value=20),
    ]
    rows = feature_rows(A.as_city(), records, start=ORIGIN, end=ORIGIN, policy=POLICY)
    assert at(rows, "aqi_openweather") == 5
    assert at(rows, "aqi_aqicn") == 156
    assert at(rows, "aqi_modeled") is None
    assert at(rows, "temperature_c") == 20
    assert (
        at(
            feature_rows(A.as_city(), records[:-1], start=ORIGIN, end=ORIGIN, policy=POLICY),
            "temperature_c_fallback",
        )
        == 1
    )


def test_seasonal_fit_does_not_see_future_or_other_cities():
    old = ORIGIN - (7 * 24 + 1) * HOUR
    profile = fit_seasonal(
        A.as_city(),
        [
            sample(stamp=old, value=11),
            sample(stamp=old, available=ORIGIN, value=99),
            sample(B, stamp=old, value=55),
        ],
        train_end=ORIGIN - HOUR,
        policy=POLICY,
    )
    rows = feature_rows(
        A.as_city(),
        [sample(metric="humidity_pct", value=40)],
        start=ORIGIN,
        end=ORIGIN,
        policy=POLICY,
        seasonal=profile,
    )
    assert at(rows, "temperature_c") == 11
    with pytest.raises(ValueError, match="seasonal fit"):
        feature_rows(
            A.as_city(), [], start=ORIGIN - HOUR, end=ORIGIN, policy=POLICY, seasonal=profile
        )


def test_targets_cover_all_outputs_use_exact_join_and_purge():
    provider = "aqicn"
    station = SourceKind.STATION_MEASUREMENT
    references = {output: (provider, station) for output in Output}
    policy = POLICY.model_copy(update={"label_references": references})
    labels = {
        "aqi_aqicn": 100,
        "temperature_c": 20,
        "precipitation_mm": 0.12,
        "humidity_pct": 50,
        "uv_index": 1,
        "wind_speed_kmh": 4,
        "wind_direction_deg": 90,
    }
    records = [
        sample(stamp=ORIGIN + HOUR * 24, metric=key, value=value, provider=provider, kind=station)
        for key, value in labels.items()
    ]
    records += [
        sample(stamp=ORIGIN + HOUR + timedelta(minutes=3), provider=provider, kind=station),
        sample(
            stamp=ORIGIN + HOUR,
            metric="uv_index",
            provider=provider,
            kind=SourceKind.EXTERNAL_FORECAST,
        ),
        sample(B, stamp=ORIGIN + HOUR, provider=provider, kind=station),
    ]
    assert not target_rows(
        A.as_city(), records, origins=[ORIGIN], as_of=ORIGIN + 23 * HOUR, policy=policy
    )
    rows = target_rows(
        A.as_city(), records, origins=[ORIGIN], as_of=ORIGIN + 24 * HOUR, policy=policy
    )
    assert len(rows) == len(Output) and all(row["horizon_hours"] == 24 for row in rows)
    assert next(row for row in rows if row["output"] == "rain_probability_pct")["value"] == 1
    wind = next(row for row in rows if row["output"] == "wind_direction_deg")
    assert wind["direction_sin"] == pytest.approx(1)
    inputs = [
        {"city_id": A.city_id, "origin": epoch(ORIGIN), "feature": k, "value": 12}
        for k in ("temperature_c", "target", "provider")
    ]
    label = wind | {
        "origin": epoch(ORIGIN),
        "valid_at": epoch(ORIGIN + 24 * HOUR),
        "available_at": epoch(ORIGIN + 24 * HOUR),
    }
    assert latest_inputs(inputs, A.city_id, policy)[1] == {"temperature_c": 12}
    assert not training_rows(
        inputs,
        [label],
        city_id=A.city_id,
        output=Output.WIND_DIRECTION,
        horizon=24,
        split_end=ORIGIN + 23 * HOUR,
        policy=policy,
    )
    assert (
        training_rows(
            inputs,
            [label],
            city_id=A.city_id,
            output=Output.WIND_DIRECTION,
            horizon=24,
            split_end=ORIGIN + 24 * HOUR,
            policy=policy,
        )[0]["label"]
        == 90
    )


def test_repeated_ingestion_city_isolation_partial_failures_and_audit():
    origin = floor_hour(datetime.now(UTC))
    store = MemoryStore()
    registry = PersistentCityRegistry(store, 2)
    for place in (A, B):
        registry.register(place)
        registry.set_active(place.city_id, True)

    def feed(city):
        place = A if city.city_id == A.city_id else B
        return [source(place, origin, temperature_c=11 if place == A else 30)]

    def missing_station(city):
        if city.city_id == B.city_id:
            raise ProviderError(ErrorCategory.UNAVAILABLE)
        return []

    pipeline = HourlyPipeline(
        store,
        registry,
        POLICY,
        [
            Source("weather", "openweather", feed),
            Source("station", "aqicn", missing_station),
        ],
    )
    results = pipeline.run(as_of=datetime.now(UTC))
    assert {row.status for row in results} == {"partial"}
    first = store.read(OBSERVATIONS, A.city_id)
    again = pipeline.run(as_of=datetime.now(UTC), city_id=A.city_id)
    assert first == store.read(OBSERVATIONS, A.city_id)
    assert len(first) == 1 and again[0].accepted == 1
    assert store.read(OBSERVATIONS, B.city_id)[0]["value"] == 30
    assert len(store.read(RUNS, A.city_id)) == 2
    assert len(store.read(FAILURES, B.city_id)) == 1
    assert store.read(FEATURES, B.city_id)
    assert any(item["reason"] == "duplicate" for item in again[0].quality)


@pytest.mark.parametrize(
    "which,coordinates,offset,expected",
    [
        ("coordinate", (31.08, 74.49), 5, "station_outside_radius"),
        ("city", (31.52, 74.35), 7, "stale_observation"),
    ],
)
def test_lahore_aqicn_thresholds_regression(which, coordinates, offset, expected):
    from agentweather.data.sources.aqicn import AQICN, StationUnavailable

    class Feed:
        def request(self, *args, **kwargs):
            return {
                "status": "ok",
                "data": {
                    "idx": 7,
                    "aqi": 120,
                    "city": {"geo": coordinates},
                    "time": {"iso": (ORIGIN - offset * HOUR).isoformat()},
                },
            }

    api = AQICN(Feed(), "fixture")
    with pytest.raises(StationUnavailable) as failure:
        getattr(api, f"{which}_feed")(B.as_city(), as_of=ORIGIN)
    assert failure.value.evidence["reason"] == expected


def test_checked_repository_policy_is_fail_closed():
    from agentweather.data.quality import read_pipeline_policy

    policy = read_pipeline_policy(Path(__file__).resolve().parents[2] / "configs")
    assert not policy.retention and policy.rolling_windows_hours[-1] == 72
    assert policy.aqi_metric == "aqi_aqicn"


def test_source_degradation_is_city_scoped():
    origin = floor_hour(datetime.now(UTC))
    store = MemoryStore()
    registry = PersistentCityRegistry(store, 1)
    registry.register(A)
    registry.set_active(A.city_id, True)
    responses = iter(([source(A, origin, temperature_c=15)], []))
    pipeline = HourlyPipeline(
        store,
        registry,
        POLICY,
        [
            Source("weather", "openweather", lambda _: next(responses)),
        ],
    )
    assert pipeline.run(as_of=datetime.now(UTC))[0].status == "success"
    degraded = pipeline.run(as_of=datetime.now(UTC))[0]
    assert degraded.status == "partial"
    assert any(item["reason"] == "source_degradation" for item in degraded.quality)
