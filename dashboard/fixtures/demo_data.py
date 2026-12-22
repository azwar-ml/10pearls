"""Deterministic DEMONSTRATION fixtures for the AgentWeather dashboard.

Everything here is synthetic. It is generated from ``random.Random`` seeded with
``zlib.crc32(city_id)`` relative to the fixed reference instant ``DEMO_NOW``; it never
reads the clock, the network, the disk or any credential. Pure standard library.

Values are physically plausible for the city and season (diurnal temperature cycle,
humidity anti-correlated with temperature, UV driven by local solar time, rain bursts,
circular wind-direction random walk) but they are **not real observations or forecasts**
and must always be presented as demonstration data.
"""

from __future__ import annotations

import math
import random
import re
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from typing import Literal
from zoneinfo import ZoneInfo

from dashboard.services.contracts import (
    AgentActivity,
    AgentEvent,
    AgentStatus,
    AirQualityReport,
    AlertView,
    Availability,
    CacheStats,
    CacheStatus,
    CitySummary,
    CurrentConditions,
    DependencePoint,
    DriftCheckView,
    DriftSummary,
    ExplanationBundle,
    FeatureContribution,
    FeatureDistribution,
    FeatureImportance,
    ForecastBundle,
    GraphEdge,
    GraphNode,
    HistoricalAnalytics,
    HistoricalObservation,
    LlmCall,
    LogEntry,
    ModelMetric,
    ModelPerformance,
    ModelVersionInfo,
    Output,
    OutputSeries,
    PipelineRun,
    PollutantReading,
    PredictionExplanation,
    PredictionSample,
    ProviderHealth,
    RetrainingEvent,
    SeriesPoint,
    ShapSample,
    SourceQuality,
    StationInfo,
    SystemHealth,
    TrainingHistoryPoint,
    WeatherReport,
)

DEMO_NOW = datetime(2026, 3, 14, 6, 0, tzinfo=UTC)
HIST_H = 24 * 90
FUT_H = 24
HOUR = timedelta(hours=1)
NOT_ONBOARDED = (
    "City is not onboarded. Search is read-only; onboarding requires an explicit operator action."
)
UNKNOWN_CITY = "Unknown city"
FEATURE_VERSION = "fs-v2"
LLM_MODEL = "openai/gpt-oss-20b"

# Cache policy, mirrors configs/cache.yaml (seconds): (fresh, ttl).
CACHE_POLICY = {
    "agentweather": (600, 1800),
    "openweather": (300, 900),
    "open_meteo": (900, 1800),
}

OW_LABELS = ("Good", "Fair", "Moderate", "Poor", "Very poor")
AQ_ATTRIBUTION = "World Air Quality Index Project and originating EPA"

OUTPUTS: tuple[Output, ...] = tuple(Output)
UNITS: dict[Output, str] = {
    Output.AQI: "",
    Output.TEMPERATURE: "°C",
    Output.PRECIPITATION: "mm",
    Output.RAIN_PROBABILITY: "%",
    Output.HUMIDITY: "%",
    Output.UV: "",
    Output.WIND_SPEED: "km/h",
    Output.WIND_DIRECTION: "°",
}
# Typical standard deviation of each output (used to scale errors / attributions).
OUT_SIGMA: dict[Output, float] = {
    Output.AQI: 25.0,
    Output.TEMPERATURE: 5.0,
    Output.PRECIPITATION: 1.2,
    Output.RAIN_PROBABILITY: 25.0,
    Output.HUMIDITY: 15.0,
    Output.UV: 3.0,
    Output.WIND_SPEED: 7.0,
    Output.WIND_DIRECTION: 90.0,
}
# Horizon-1 error of the champion model per output (RMSE units; Brier / circular MAE below).
BASE_ERR: dict[Output, float] = {
    Output.AQI: 6.0,
    Output.TEMPERATURE: 0.7,
    Output.PRECIPITATION: 0.4,
    Output.RAIN_PROBABILITY: 0.045,
    Output.HUMIDITY: 3.5,
    Output.UV: 0.4,
    Output.WIND_SPEED: 2.0,
    Output.WIND_DIRECTION: 18.0,
}
LSTM_CHAMPIONS = frozenset({Output.WIND_DIRECTION})

# ----------------------------------------------------------------------------- catalogue


@dataclass(frozen=True)
class Climate:
    tmean: float
    tamp: float
    trend: float  # °C per day drift over the 90-day window (winter -> spring)
    hum: float
    wind: float
    rain_p: float  # hourly probability a rain burst starts
    cloud_base: float
    uv_peak: float
    pm25: float
    pm10_ratio: float
    aqi_scale: Literal["openweather_1_to_5", "aqicn_reported"]


@dataclass(frozen=True)
class CityDef:
    city_id: str
    name: str
    country_code: str
    country_name: str
    region: str | None
    latitude: float
    longitude: float
    timezone: str
    mode: Literal["managed", "on_demand"]
    active: bool
    onboarding: str
    lifecycle: str
    has_models: bool
    caps: dict[str, str]
    climate: Climate | None
    registered: bool = True
    forecast_age_min: int | None = None  # None = no ML forecast
    station: tuple[str, float, float, float] | None = None  # name, lat, lon, distance_km

    @property
    def slug(self) -> str:
        return self.city_id.removeprefix("demo-")


_AQ_OK = {"openweather": "available", "aqicn": "available", "open_meteo": "available"}
_AQ_NO = {"openweather": "available", "aqicn": "unavailable", "open_meteo": "available"}

_REGISTERED: tuple[CityDef, ...] = (
    CityDef(
        "demo-lahore-pk",
        "Lahore",
        "PK",
        "Pakistan",
        "Punjab",
        31.5497,
        74.3436,
        "Asia/Karachi",
        "managed",
        True,
        "ready",
        "forecast_ready",
        True,
        _AQ_NO,
        Climate(22.5, 7.5, 0.11, 48, 9, 0.03, 0.25, 9.0, 62, 1.7, "openweather_1_to_5"),
        forecast_age_min=0,
    ),
    CityDef(
        "demo-london-gb",
        "London",
        "GB",
        "United Kingdom",
        "England",
        51.5072,
        -0.1276,
        "Europe/London",
        "managed",
        True,
        "ready",
        "forecast_ready",
        True,
        _AQ_OK,
        Climate(8.5, 3.0, 0.08, 78, 17, 0.12, 0.6, 3.0, 11, 1.5, "aqicn_reported"),
        forecast_age_min=0,
        station=("Marylebone Road (demo station)", 51.5225, -0.1546, 3.2),
    ),
    CityDef(
        "demo-newyork-us",
        "New York",
        "US",
        "United States",
        "New York",
        40.7128,
        -74.006,
        "America/New_York",
        "managed",
        True,
        "ready",
        "forecast_ready",
        True,
        _AQ_OK,
        Climate(6.5, 4.0, 0.12, 58, 16, 0.07, 0.4, 4.5, 9, 1.5, "aqicn_reported"),
        forecast_age_min=0,
        station=("Manhattan PS 19 (demo station)", 40.7296, -73.9857, 2.1),
    ),
    CityDef(
        "demo-toronto-ca",
        "Toronto",
        "CA",
        "Canada",
        "Ontario",
        43.6532,
        -79.3832,
        "America/Toronto",
        "managed",
        True,
        "ready",
        "temporarily_unavailable",
        True,
        _AQ_OK,
        Climate(0.5, 3.2, 0.09, 68, 18, 0.08, 0.5, 3.0, 8, 1.4, "aqicn_reported"),
        forecast_age_min=52,
        station=("Toronto Downtown (demo station)", 43.6629, -79.3957, 1.8),
    ),
    CityDef(
        "demo-tokyo-jp",
        "Tokyo",
        "JP",
        "Japan",
        "Tokyo",
        35.6762,
        139.6503,
        "Asia/Tokyo",
        "on_demand",
        True,
        "ready",
        "forecast_ready",
        True,
        _AQ_OK,
        Climate(11.5, 5.0, 0.10, 55, 11, 0.07, 0.4, 5.5, 14, 1.6, "aqicn_reported"),
        forecast_age_min=34,
        station=("Chiyoda (demo station)", 35.6938, 139.7538, 4.4),
    ),
    CityDef(
        "demo-dubai-ae",
        "Dubai",
        "AE",
        "United Arab Emirates",
        "Dubai",
        25.2048,
        55.2708,
        "Asia/Dubai",
        "on_demand",
        True,
        "awaiting_training",
        "initializing",
        False,
        _AQ_OK,
        Climate(26.0, 5.0, 0.12, 52, 15, 0.01, 0.15, 9.5, 42, 2.4, "aqicn_reported"),
        forecast_age_min=0,  # provider forecast issued now (not an AgentWeather forecast)
        station=("Dubai Healthcare City (demo station)", 25.2294, 55.3231, 6.0),
    ),
    CityDef(
        "demo-sydney-au",
        "Sydney",
        "AU",
        "Australia",
        "New South Wales",
        -33.8688,
        151.2093,
        "Australia/Sydney",
        "on_demand",
        True,
        "insufficient_data",
        "insufficient_data",
        False,
        _AQ_OK,
        Climate(22.5, 4.0, -0.05, 68, 15, 0.08, 0.4, 7.5, 7, 1.5, "aqicn_reported"),
        station=("Sydney CBD (demo station)", -33.8731, 151.2065, 2.5),
    ),
)


def _cand(
    cid: str, name: str, cc: str, country: str, region: str, lat: float, lon: float, tz: str
) -> CityDef:
    return CityDef(
        cid,
        name,
        cc,
        country,
        region,
        lat,
        lon,
        tz,
        "on_demand",
        False,
        "pending",
        "initializing",
        False,
        {},
        None,
        registered=False,
    )


_CANDIDATES: tuple[CityDef, ...] = (
    _cand(
        "demo-london-ca-on",
        "London",
        "CA",
        "Canada",
        "Ontario",
        42.9849,
        -81.2453,
        "America/Toronto",
    ),
    _cand(
        "demo-paris-fr", "Paris", "FR", "France", "Île-de-France", 48.8566, 2.3522, "Europe/Paris"
    ),
    _cand(
        "demo-paris-us-tx",
        "Paris",
        "US",
        "United States",
        "Texas",
        33.6609,
        -95.5555,
        "America/Chicago",
    ),
    _cand(
        "demo-springfield-us-il",
        "Springfield",
        "US",
        "United States",
        "Illinois",
        39.7817,
        -89.6501,
        "America/Chicago",
    ),
    _cand(
        "demo-springfield-us-mo",
        "Springfield",
        "US",
        "United States",
        "Missouri",
        37.2090,
        -93.2923,
        "America/Chicago",
    ),
    _cand(
        "demo-karachi-pk", "Karachi", "PK", "Pakistan", "Sindh", 24.8607, 67.0011, "Asia/Karachi"
    ),
    _cand("demo-berlin-de", "Berlin", "DE", "Germany", "Berlin", 52.52, 13.405, "Europe/Berlin"),
    _cand(
        "demo-nairobi-ke",
        "Nairobi",
        "KE",
        "Kenya",
        "Nairobi County",
        -1.2921,
        36.8219,
        "Africa/Nairobi",
    ),
)

_ALL: dict[str, CityDef] = {c.city_id: c for c in (*_REGISTERED, *_CANDIDATES)}


def registered_cities() -> tuple[CityDef, ...]:
    return _REGISTERED


def catalogue() -> tuple[CityDef, ...]:
    return (*_REGISTERED, *_CANDIDATES)


def get_city(city_id: str) -> CityDef | None:
    return _ALL.get(city_id)


def to_summary(c: CityDef) -> CitySummary:
    return CitySummary(
        city_id=c.city_id,
        name=c.name,
        country_code=c.country_code,
        country_name=c.country_name,
        region=c.region,
        latitude=c.latitude,
        longitude=c.longitude,
        timezone=c.timezone,
        mode=c.mode,
        active=c.active,
        onboarding_status=c.onboarding,  # type: ignore[arg-type]
        lifecycle=c.lifecycle,  # type: ignore[arg-type]
        source_capabilities=dict(c.caps),  # type: ignore[arg-type]
        has_trained_models=c.has_models,
    )


# ----------------------------------------------------------------------------- helpers


def _seed(*parts: str) -> random.Random:
    return random.Random(zlib.crc32("|".join(parts).encode()))


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _r(x: float | None, n: int = 1) -> float | None:
    return None if x is None else round(x, n)


def _hour_floor(t: datetime) -> datetime:
    return t.replace(minute=0, second=0, microsecond=0)


def _stamp(t: datetime) -> str:
    return f"{t:%Y%m%dT%H}Z"


def forecast_issued_at(c: CityDef) -> datetime | None:
    if c.forecast_age_min is None:
        return None
    return DEMO_NOW - timedelta(minutes=c.forecast_age_min)


def forecast_origin(c: CityDef) -> datetime | None:
    issued = forecast_issued_at(c)
    return None if issued is None else _hour_floor(issued)


def forecast_run_id(c: CityDef) -> str:
    origin = forecast_origin(c) or DEMO_NOW
    return f"fr-{c.slug}-{_stamp(origin)}"


def _koff(t: datetime) -> int:
    return round((t - DEMO_NOW) / HOUR)


def not_onboarded() -> Availability:
    return Availability(state="not_initialized", reason=NOT_ONBOARDED)


def unknown() -> Availability:
    return Availability(state="unavailable", reason=UNKNOWN_CITY)


# ----------------------------------------------------------------------------- alert scenarios

# (rule_id, start_hour, end_hour, peak) relative to DEMO_NOW. Thresholds: configs/alert_rules.yaml.
SCENARIOS: dict[str, tuple[tuple[str, int, int, float], ...]] = {
    "demo-lahore-pk": (
        ("uv_high", -1, 3, 9.2),
        ("likely_rain", -40, -34, 86),
        ("strong_wind", 18, 23, 58),
    ),
    "demo-london-gb": (
        ("likely_rain", -2, 6, 88),
        ("strong_wind", -36, -28, 61),
        ("humidity_high", 10, 20, 93),
    ),
    "demo-newyork-us": (
        ("strong_wind", -3, 5, 63),
        ("heavy_rain", -27, -25, 22),
        ("likely_rain", 9, 16, 84),
    ),
    "demo-toronto-ca": (
        ("likely_rain", -1, 4, 85),
        ("strong_wind", -40, -30, 58),
        ("humidity_high", 12, 20, 92),
    ),
    "demo-tokyo-jp": (
        ("likely_rain", -1, 5, 82),
        ("humidity_high", -30, -22, 94),
        ("strong_wind", 15, 21, 57),
    ),
}
RULES: dict[str, tuple[str, str, float, str, str]] = {
    # rule: (category, severity, threshold, audience, label)
    "likely_rain": ("precipitation", "advisory", 80, "general_public", "Rain likely"),
    "heavy_rain": ("precipitation", "high", 20, "general_public", "Heavy rain"),
    "strong_wind": ("wind", "high", 55, "outdoor_workers", "Strong wind"),
    "humidity_high": ("humidity", "advisory", 90, "sensitive_groups", "Very high humidity"),
    "uv_high": ("uv", "high", 8, "outdoor_workers", "High UV index"),
}


# ----------------------------------------------------------------------------- timeline


@dataclass(slots=True)
class Hour:
    at: datetime
    local_hour: int
    temp: float
    hum: float
    precip: float
    rain_p: float
    uv: float
    wind: float
    wdir: float
    cloud: float
    pm25: float
    pm10: float
    co: float
    no2: float
    so2: float
    o3: float
    aqi: float


def _piece(bp: tuple[tuple[float, float, float, float], ...], c: float) -> float:
    for c_lo, c_hi, i_lo, i_hi in bp:
        if c <= c_hi:
            return i_lo + (i_hi - i_lo) * (max(c, c_lo) - c_lo) / (c_hi - c_lo)
    return bp[-1][3]


_BP = {
    "pm25": (
        (0, 12, 0, 50),
        (12, 35.4, 50, 100),
        (35.4, 55.4, 100, 150),
        (55.4, 150.4, 150, 200),
        (150.4, 250.4, 200, 300),
        (250.4, 500, 300, 500),
    ),
    "pm10": (
        (0, 54, 0, 50),
        (54, 154, 50, 100),
        (154, 254, 100, 150),
        (254, 354, 150, 200),
        (354, 424, 200, 300),
        (424, 604, 300, 500),
    ),
    "o3": (
        (0, 54, 0, 50),
        (54, 70, 50, 100),
        (70, 85, 100, 150),
        (85, 105, 150, 200),
        (105, 200, 200, 300),
    ),
    "no2": (
        (0, 53, 0, 50),
        (53, 100, 50, 100),
        (100, 360, 100, 150),
        (360, 649, 150, 200),
        (649, 1249, 200, 300),
    ),
    "so2": (
        (0, 35, 0, 50),
        (35, 75, 50, 100),
        (75, 185, 100, 150),
        (185, 304, 150, 200),
        (304, 604, 200, 300),
    ),
    "co": (
        (0, 4.4, 0, 50),
        (4.4, 9.4, 50, 100),
        (9.4, 12.4, 100, 150),
        (12.4, 15.4, 150, 200),
        (15.4, 30.4, 200, 300),
    ),
}
# µg/m³ -> native sub-index unit (ppb, ppm). Particulates are used as µg/m³ directly.
_TO_NATIVE = {
    "pm25": 1.0,
    "pm10": 1.0,
    "o3": 1 / 2.0,
    "no2": 1 / 1.88,
    "so2": 1 / 2.62,
    "co": 1 / 1145.0,
}
_OW_CLASS = {
    "so2": (20, 80, 250, 350),
    "no2": (40, 70, 150, 200),
    "pm10": (20, 50, 100, 200),
    "pm25": (10, 25, 50, 75),
    "o3": (60, 100, 140, 180),
    "co": (4400, 9400, 12400, 15400),
}


def sub_index(code: str, ug_m3: float) -> float:
    return _piece(_BP[code], ug_m3 * _TO_NATIVE[code])


def ow_class(code: str, ug_m3: float) -> int:
    return 1 + sum(ug_m3 > t for t in _OW_CLASS[code])


def _pollutant_values(h: Hour) -> dict[str, float]:
    return {"pm25": h.pm25, "pm10": h.pm10, "co": h.co, "no2": h.no2, "so2": h.so2, "o3": h.o3}


def _overrides(city_id: str) -> dict[int, list[tuple[str, float]]]:
    out: dict[int, list[tuple[str, float]]] = {}
    for rule, start, end, peak in SCENARIOS.get(city_id, ()):
        for k in range(start, end):
            s = _clamp(math.sin(math.pi * (k - start + 0.5) / (end - start)), 0.2, 1.0)
            thr = RULES[rule][2]
            out.setdefault(k, []).append((rule, thr + 0.5 + (peak - thr - 0.5) * s))
    return out


@lru_cache(maxsize=16)
def timeline(city_id: str) -> tuple[Hour, ...]:
    """Hourly synthetic series for ``DEMO_NOW - 90 d`` .. ``DEMO_NOW + 24 h``."""
    c = _ALL[city_id]
    cl = c.climate
    if cl is None:
        raise KeyError(city_id)
    rng = _seed(city_id)
    zone = ZoneInfo(c.timezone)
    ov = _overrides(city_id)
    anom = gust = lpm = 0.0
    cloud = 0.4
    raining = False
    wdir = rng.uniform(0, 360)
    rows: list[Hour] = []
    for k in range(-HIST_H, FUT_H + 1):
        at = DEMO_NOW + timedelta(hours=k)
        lh = at.astimezone(zone).hour
        ang = lh - 12.0
        sun = max(0.0, math.cos(ang / 6.5 * math.pi / 2)) if abs(ang) < 6.5 else 0.0
        raining = rng.random() < (0.72 if raining else cl.rain_p)
        cloud = _clamp(
            cloud + 0.25 * ((0.85 if raining else cl.cloud_base) - cloud) + rng.gauss(0, 0.08),
            0.0,
            1.0,
        )
        anom = 0.96 * anom + rng.gauss(0, 0.45)
        base_t = cl.tmean + cl.trend * (k / 24)
        diurnal = cl.tamp * math.cos(2 * math.pi * (lh + 0.5 - 15) / 24) * (1 - 0.35 * cloud)
        temp = base_t + diurnal + anom - (1.2 if raining else 0.0) + rng.gauss(0, 0.3)
        hum = _clamp(
            cl.hum
            - 1.8 * (temp - base_t)
            + 14 * (cloud - 0.4)
            + (8 if raining else 0)
            + rng.gauss(0, 2.0),
            8,
            100,
        )
        precip = (0.15 + rng.expovariate(1 / 1.1)) if raining else 0.0
        dry = min(1.0, cl.rain_p * 7)
        raw = 100 * (0.55 * cloud**2 + (0.4 if raining else 0.0))
        rain_p = _clamp(raw * (0.3 + 0.7 * dry) + rng.gauss(0, 3), 0, 100)
        uv = cl.uv_peak * sun**1.6 * (1 - 0.65 * cloud)
        gust = 0.9 * gust + rng.gauss(0, 0.2)
        wind = max(
            0.8,
            cl.wind * (0.8 + 0.4 * sun) * math.exp(0.6 * gust)
            + (2.5 if raining else 0)
            + rng.gauss(0, 1.0),
        )
        wdir = (wdir + rng.gauss(0, 14)) % 360
        lpm = 0.97 * lpm + rng.gauss(0, 0.07)
        pm25 = max(
            1.0,
            cl.pm25
            * (1 + 0.35 * math.cos(2 * math.pi * (lh - 8) / 24))
            * math.exp(lpm)
            * (0.6 if raining else 1.0),
        )
        rush = max(0.0, math.cos(2 * math.pi * (lh - 8) / 24))
        pm10 = pm25 * cl.pm10_ratio * (1 + rng.gauss(0, 0.05))
        co = 150 + 8 * pm25 + 40 * rush + rng.gauss(0, 10)
        no2 = 6 + 0.28 * pm25 + 10 * rush + rng.gauss(0, 1.5)
        so2 = 2 + 0.06 * pm25 + rng.gauss(0, 0.3)
        o3 = max(5.0, 25 + 55 * sun * (1 - 0.5 * cloud) - 0.2 * pm25 + rng.gauss(0, 3))
        for rule, val in ov.get(k, ()):
            if rule in ("likely_rain", "heavy_rain"):
                rain_p = max(rain_p, val if rule == "likely_rain" else 95.0)
                cloud = max(cloud, 0.85)
                hum = max(hum, 86 if rule == "likely_rain" else 92)
                precip = max(precip, 0.6 if rule == "likely_rain" else val)
            elif rule == "strong_wind":
                wind = max(wind, val)
            elif rule == "humidity_high":
                hum = max(hum, min(100.0, val))
            elif rule == "uv_high":
                uv = max(uv, val)
        if all(rule != "humidity_high" for rule, _ in ov.get(k, ())):
            hum = min(hum, 86.0)  # Keep the series consistent with the scripted humidity alerts.
        h = Hour(
            at,
            lh,
            temp,
            hum,
            precip,
            rain_p,
            uv,
            wind,
            wdir,
            cloud,
            pm25,
            pm10,
            co,
            no2,
            so2,
            o3,
            0.0,
        )
        if cl.aqi_scale == "openweather_1_to_5":
            h.aqi = float(max(ow_class(code, v) for code, v in _pollutant_values(h).items()))
        else:
            h.aqi = float(
                round(
                    max(
                        sub_index(code, h.pm25 if code == "pm25" else v)
                        for code, v in _pollutant_values(h).items()
                    )
                )
            )
        rows.append(h)
    return tuple(rows)


def hour_at(city_id: str, k: int) -> Hour:
    tl = timeline(city_id)
    return tl[int(_clamp(k + HIST_H, 0, len(tl) - 1))]


_ATTR: dict[Output, str] = {
    Output.AQI: "aqi",
    Output.TEMPERATURE: "temp",
    Output.PRECIPITATION: "precip",
    Output.RAIN_PROBABILITY: "rain_p",
    Output.HUMIDITY: "hum",
    Output.UV: "uv",
    Output.WIND_SPEED: "wind",
    Output.WIND_DIRECTION: "wdir",
}
_DEC: dict[Output, int] = {
    Output.AQI: 0,
    Output.TEMPERATURE: 1,
    Output.PRECIPITATION: 2,
    Output.RAIN_PROBABILITY: 0,
    Output.HUMIDITY: 1,
    Output.UV: 1,
    Output.WIND_SPEED: 1,
    Output.WIND_DIRECTION: 0,
}


def value_of(h: Hour, out: Output) -> float:
    v = float(getattr(h, _ATTR[out]))
    if out is Output.WIND_DIRECTION:
        v = round(v) % 360
    elif out is Output.AQI:
        v = float(round(v))
    else:
        v = round(v, _DEC[out])
    return max(0.0, v) if out is not Output.TEMPERATURE else v


def aqi_scale_of(c: CityDef) -> str | None:
    return c.climate.aqi_scale if c.climate else None


# ----------------------------------------------------------------------------- champion models


def champion_family(out: Output) -> Literal["lstm", "random_forest"]:
    return "lstm" if out in LSTM_CHAMPIONS else "random_forest"


def challenger_family(out: Output) -> Literal["lstm", "random_forest"]:
    return "random_forest" if out in LSTM_CHAMPIONS else "lstm"


_SHORT = {"random_forest": "rf", "lstm": "lstm", "sarimax": "sarimax", "seasonal_naive": "naive"}


def version_name(family: str, out: Output, n: int) -> str:
    return f"{_SHORT[family]}-{out.value}-v{n}"


def champion_version(out: Output) -> str:
    return version_name(champion_family(out), out, 3)


# ----------------------------------------------------------------------------- weather views


def _condition(h: Hour) -> tuple[str, str]:
    day = 6 <= h.local_hour <= 18
    if h.precip >= 5:
        return "Heavy rain", "rainy"
    if h.precip > 0.1:
        return "Rain", "rainy"
    if h.hum > 93 and h.wind < 8:
        return "Fog", "foggy"
    if h.cloud > 0.7:
        return "Overcast", "cloud"
    if h.cloud > 0.4:
        return "Partly cloudy", "partly_cloudy_day" if day else "partly_cloudy_night"
    return ("Sunny", "sunny") if day else ("Clear", "clear_night")


def _local_day_range(c: CityDef, k0: int) -> tuple[float, float]:
    zone = ZoneInfo(c.timezone)
    day = DEMO_NOW.astimezone(zone).date()
    temps = [
        h.temp for h in timeline(c.city_id)[HIST_H - 36 :] if h.at.astimezone(zone).date() == day
    ]
    return max(temps), min(temps)


@lru_cache(maxsize=16)
def build_current(city_id: str) -> CurrentConditions:
    c = _ALL[city_id]
    outage = c.lifecycle == "temporarily_unavailable"
    k = -1 if outage else 0
    h = hour_at(city_id, k)
    cond, icon = _condition(h)
    hi, lo = _local_day_range(c, 0)
    ws = h.wind
    feels = (
        h.temp - 0.12 * ws * (1 if h.temp < 12 else 0) + (0.04 * (h.hum - 50) if h.temp > 24 else 0)
    )
    scale = c.climate.aqi_scale if c.climate else None
    return CurrentConditions(
        city_id=city_id,
        availability=Availability(
            state="partial",
            reason="Provider outage: showing the last cached observation (42 min old).",
        )
        if outage
        else Availability(state="available"),
        origin="demo",
        provider="OpenWeather",
        source_kind="model_estimate",  # type: ignore[arg-type]
        observed_at=DEMO_NOW - timedelta(minutes=42 if outage else 10),
        condition=cond,
        condition_icon=icon,
        temperature_c=_r(h.temp),
        feels_like_c=_r(feels),
        high_c=_r(hi),
        low_c=_r(lo),
        humidity_pct=_r(h.hum),
        precipitation_mm=_r(h.precip, 2),
        rain_probability_pct=_r(h.rain_p, 0),
        uv_index=_r(h.uv),
        wind_speed_kmh=_r(ws),
        wind_direction_deg=float(round(h.wdir) % 360),
        aqi=value_of(h, Output.AQI),
        aqi_scale=scale,  # type: ignore[arg-type]
    )


def _series(city_id: str, out: Output, k0: int, *, provider: bool) -> OutputSeries:
    at0 = DEMO_NOW + timedelta(hours=k0)
    bands = out in (Output.TEMPERATURE, Output.HUMIDITY) and not provider
    hist: list[SeriesPoint] = []
    if out is not Output.RAIN_PROBABILITY:
        hist = [
            SeriesPoint(at=DEMO_NOW + timedelta(hours=k), value=value_of(hour_at(city_id, k), out))
            for k in range(k0 - 23, k0 + 1)
        ]
    fc: list[SeriesPoint] = []
    for n in range(1, 25):
        v = value_of(hour_at(city_id, k0 + n), out)
        lo = hi = None
        if bands:
            sig = (0.5 + 0.09 * n) if out is Output.TEMPERATURE else (2.0 + 0.5 * n)
            lo, hi = round(v - 1.28 * sig, 1), round(v + 1.28 * sig, 1)
            if out is Output.HUMIDITY:
                lo, hi = max(0.0, lo), min(100.0, hi)
        fc.append(SeriesPoint(at=at0 + n * HOUR, value=v, lower=lo, upper=hi))
    return OutputSeries(
        output=out,
        unit=UNITS[out],
        history=hist,
        forecast=fc,
        model_version=None if provider else champion_version(out),
    )


@lru_cache(maxsize=16)
def build_forecast(city_id: str) -> ForecastBundle:
    c = _ALL[city_id]
    issued = forecast_issued_at(c)
    origin = forecast_origin(c)
    if issued is None or origin is None:
        return ForecastBundle(
            city_id=city_id,
            origin="demo",
            provider="agentweather (demo)",
            availability=Availability(
                state="unavailable",
                reason="Insufficient historical data: about 200 h available, 720 h required "
                "before models can be trained.",
            ),
        )
    k0 = _koff(origin)
    scale = c.climate.aqi_scale if c.climate else None
    if not c.has_models:  # Dubai: provider forecast only, never labelled as AgentWeather ML.
        series = {}
        for out in OUTPUTS:
            if out is Output.AQI:
                series[out] = OutputSeries(
                    output=out,
                    unit="",
                    availability=Availability(
                        state="unavailable",
                        reason="The provider forecast does not include a validated AQI series.",
                    ),
                )
            else:
                series[out] = _series(city_id, out, k0, provider=True)
        return ForecastBundle(
            city_id=city_id,
            origin="provider_forecast",
            provider="Open-Meteo",
            availability=Availability(
                state="partial",
                reason="AgentWeather models not initialized; showing provider forecast",
            ),
            run_id=f"pf-{c.slug}-{_stamp(origin)}",
            forecast_origin=origin,
            issued_at=issued,
            aqi_scale=scale,  # type: ignore[arg-type]
            series=series,
        )
    avail = Availability(state="available")
    if c.lifecycle == "temporarily_unavailable":
        avail = Availability(
            state="partial",
            reason="Provider outage: serving the last cached forecast, issued 52 min ago.",
        )
    return ForecastBundle(
        city_id=city_id,
        availability=avail,
        origin="demo",
        provider="agentweather (demo)",
        run_id=forecast_run_id(c),
        forecast_origin=origin,
        issued_at=issued,
        aqi_scale=scale,  # type: ignore[arg-type]
        series={out: _series(city_id, out, k0, provider=False) for out in OUTPUTS},
    )


@lru_cache(maxsize=16)
def build_air_quality(city_id: str) -> AirQualityReport:
    c = _ALL[city_id]
    cl = c.climate
    assert cl is not None
    ow = cl.aqi_scale == "openweather_1_to_5"
    outage = c.lifecycle == "temporarily_unavailable"
    k = -1 if outage else 0
    h = hour_at(city_id, k)
    vals = _pollutant_values(h)
    if ow:
        pol = [
            PollutantReading(
                code=code,
                value=round(v, 1),
                measure="concentration",  # type: ignore[arg-type]
                unit="µg/m³",
            )
            for code, v in vals.items()
        ]
        dom = max(vals, key=lambda code: vals[code] / _OW_CLASS[code][1])
    else:
        subs = {code: round(sub_index(code, v)) for code, v in vals.items()}
        pol = [
            PollutantReading(
                code=code,
                value=float(v),
                measure="aqicn_subindex",  # type: ignore[arg-type]
                unit="index",
            )
            for code, v in subs.items()
        ]
        dom = max(subs, key=lambda code: subs[code])
    aqi = value_of(h, Output.AQI)
    station = None
    if not ow and c.station:
        name, lat, lon, dist = c.station
        station = StationInfo(
            station_id=f"demo-st-{zlib.crc32(c.city_id.encode()) % 10000}",
            name=name,
            latitude=lat,
            longitude=lon,
            distance_km=dist,
            attribution=AQ_ATTRIBUTION,
        )
    has_fc = c.has_models or c.lifecycle != "initializing"
    forecast: list[SeriesPoint] = []
    if c.has_models:
        forecast = [
            SeriesPoint(at=DEMO_NOW + n * HOUR, value=value_of(hour_at(city_id, n), Output.AQI))
            for n in range(1, 25)
        ]
    reason = None
    state: Literal["available", "partial"] = "available"
    if outage:
        state, reason = "partial", "Provider outage: showing the last cached reading (25+ min old)."
    elif not forecast and has_fc or not c.has_models:
        state, reason = "partial", "AQI forecast unavailable until AgentWeather models exist."
    elif ow:
        reason = "AQICN station unavailable; OpenWeather model-estimated 1-5 index shown."
        state = "partial"
    return AirQualityReport(
        city_id=city_id,
        availability=Availability(state=state, reason=reason),
        origin="demo",
        provider="OpenWeather" if ow else "AQICN",
        source_kind="model_estimate" if ow else "station_measurement",  # type: ignore[arg-type]
        observed_at=DEMO_NOW - timedelta(minutes=70 if outage else 25),
        aqi=aqi,
        aqi_scale=cl.aqi_scale,  # type: ignore[arg-type]
        category=OW_LABELS[int(aqi) - 1] if ow else None,
        dominant_pollutant=dom,  # type: ignore[arg-type]
        pollutants=pol,
        station=station,
        history=[
            SeriesPoint(at=DEMO_NOW + k2 * HOUR, value=value_of(hour_at(city_id, k2), Output.AQI))
            for k2 in range(-47, 1)
        ],
        forecast=forecast,
        forecast_origin="demo" if forecast else None,
    )


def _fmt_local(c: CityDef, t: datetime) -> str:
    return f"{t.astimezone(ZoneInfo(c.timezone)):%a %H:%M}"


@lru_cache(maxsize=16)
def build_alerts(city_id: str) -> tuple[AlertView, ...]:
    c = _ALL[city_id]
    out: list[AlertView] = []
    for rule, start, end, _peak in SCENARIOS.get(city_id, ()):
        cat, sev, thr, aud, label = RULES[rule]
        vf = DEMO_NOW + timedelta(hours=start)
        vu = DEMO_NOW + timedelta(hours=end)
        window = [hour_at(city_id, k) for k in range(start, end)]
        if rule in ("likely_rain", "heavy_rain"):
            key = "rain_p" if rule == "likely_rain" else "precip"
            unit = "%" if rule == "likely_rain" else " mm"
            what = "Rain probability" if rule == "likely_rain" else "Hourly rainfall"
        elif rule == "strong_wind":
            key, unit, what = "wind", " km/h", "Wind speed"
        elif rule == "humidity_high":
            key, unit, what = "hum", "%", "Relative humidity"
        else:
            key, unit, what = "uv", "", "UV index"
        peak = max(float(getattr(h, key)) for h in window)
        verb = "peaked at" if vu <= DEMO_NOW else "is forecast to reach"
        title = f"{label} in {c.name}"
        msg = (
            f"{what} {verb} {peak:.0f}{unit} (rule {rule}, threshold {thr:g}{unit}) between "
            f"{_fmt_local(c, vf)} and {_fmt_local(c, vu)} local time. Demonstration alert."
        )
        issued = min(vf - timedelta(minutes=30), DEMO_NOW - timedelta(minutes=15))
        run = f"fr-{c.slug}-{_stamp(_hour_floor(issued))}"
        out.append(
            AlertView(
                alert_id=f"al-{c.slug}-{rule}-{vf:%Y%m%d%H}",
                city_id=city_id,
                rule_id=rule,
                category=cat,
                severity=sev,
                audience=aud,
                title=title,
                message=msg,  # type: ignore[arg-type]
                issued_at=issued,
                valid_from=vf,
                valid_until=vu,
                forecast_run_id=run,
                origin="demo",
            )
        )
    return tuple(sorted(out, key=lambda a: a.valid_from, reverse=True))


@lru_cache(maxsize=16)
def build_report(city_id: str) -> WeatherReport:
    c = _ALL[city_id]
    if c.lifecycle == "initializing" or not c.has_models and c.forecast_age_min is None:
        reason = (
            "Weather reports need an AgentWeather forecast; none exists for this city."
            if c.lifecycle == "insufficient_data"
            else "AgentWeather models are not initialized; no report can be generated."
        )
        return WeatherReport(
            city_id=city_id,
            availability=Availability(
                state="unavailable" if c.lifecycle == "insufficient_data" else "not_initialized",
                reason=reason,
            ),
        )
    fc = build_forecast(city_id)
    k0 = _koff(fc.forecast_origin or DEMO_NOW)
    window = [hour_at(city_id, k0 + n) for n in range(1, 25)]
    hi = max(h.temp for h in window)
    lo = min(h.temp for h in window)
    rain = sum(h.precip for h in window)
    pmax = max(h.rain_p for h in window)
    wmax = max(h.wind for h in window)
    uvmax = max(h.uv for h in window)
    hmax = max(h.hum for h in window)
    cond, _ = _condition(window[11])
    alerts = [a for a in build_alerts(city_id) if a.valid_until > DEMO_NOW]
    hazards = [f"{a.title}: {a.message.split(' (')[0]}." for a in alerts]
    changes = []
    if pmax >= 60:
        changes.append(f"Rain chances peak near {pmax:.0f}% with about {rain:.1f} mm in total.")
    if wmax >= 40:
        changes.append(f"Winds strengthen to roughly {wmax:.0f} km/h at times.")
    changes.append(f"Temperatures swing from {lo:.0f}°C overnight to {hi:.0f}°C in the afternoon.")
    degraded = c.lifecycle == "temporarily_unavailable"
    headline = f"{c.name}: {cond.lower()} with a high near {hi:.0f}°C"
    if hazards:
        headline += ", alerts in effect"
    summary = (
        f"{c.name} can expect {cond.lower()} conditions over the next 24 hours, with "
        f"temperatures between {lo:.0f}°C and {hi:.0f}°C and humidity up to {hmax:.0f}%. "
        f"UV reaches {uvmax:.0f} around local noon and winds peak near {wmax:.0f} km/h. "
        + (
            "Report built from the last cached forecast because of a provider outage."
            if degraded
            else "This is a demonstration report, not a real forecast."
        )
    )
    run = fc.run_id or forecast_run_id(c)
    refs = [
        f"forecast:{run}:temperature_c:h6",
        f"forecast:{run}:rain_probability_pct:h12",
        f"forecast:{run}:wind_speed_kmh:h18",
        f"forecast:{run}:uv_index:h6",
    ]
    refs += [f"alert:{a.alert_id}" for a in alerts]
    return WeatherReport(
        city_id=city_id,
        availability=Availability(state="partial", reason="Built from a stale cached forecast.")
        if degraded
        else Availability(state="available"),
        report_id=f"wr-{c.slug}-{_stamp(DEMO_NOW)}",
        generation="demo",
        model_identifier=None,
        generated_at=forecast_issued_at(c),
        period_start=DEMO_NOW,
        period_end=DEMO_NOW + timedelta(hours=24),
        headline=headline,
        summary=summary,
        highlights=[
            f"High {hi:.0f}°C, low {lo:.0f}°C",
            f"Peak UV index {uvmax:.0f}",
            f"Maximum rain probability {pmax:.0f}%",
            f"Strongest wind {wmax:.0f} km/h",
        ],
        hazards=hazards,
        expected_changes=changes,
        guidance={
            "general_public": "Illustrative: placeholder guidance for demonstration only; "
            "not real safety advice.",
            "sensitive_groups": "Illustrative: placeholder guidance for demonstration only; "
            "not real safety advice.",
            "outdoor_workers": "Illustrative: placeholder guidance for demonstration only; "
            "not real safety advice.",
        },
        fact_refs=refs,
        forecast_run_id=run,
    )


# ----------------------------------------------------------------------------- analytics


@lru_cache(maxsize=16)
def build_analytics(city_id: str) -> HistoricalAnalytics:
    c = _ALL[city_id]
    cl = c.climate
    assert cl is not None
    rng = _seed(city_id, "analytics")
    n_hours = 200 if c.lifecycle == "insufficient_data" else HIST_H
    meteo_days = {d for d in range(95) if rng.random() < 0.12}
    cols = (
        "aqi",
        "temperature_c",
        "precipitation_mm",
        "humidity_pct",
        "uv_index",
        "wind_speed_kmh",
        "wind_direction_deg",
        "pm25",
        "pm10",
        "no2",
        "o3",
    )
    obs: list[HistoricalObservation] = []
    present = dict.fromkeys(cols, 0)
    counts = {"OpenWeather": 0, "Open-Meteo": 0}
    for k in range(-n_hours + 1, 1):
        h = hour_at(city_id, k)
        provider = "Open-Meteo" if (-k) // 24 in meteo_days else "OpenWeather"
        counts[provider] += 1
        raw: dict[str, float | None] = {
            "aqi": value_of(h, Output.AQI),
            "temperature_c": round(h.temp, 1),
            "precipitation_mm": round(h.precip, 2),
            "humidity_pct": round(h.hum, 1),
            "uv_index": round(h.uv, 1),
            "wind_speed_kmh": round(h.wind, 1),
            "wind_direction_deg": float(round(h.wdir) % 360),
            "pm25": round(h.pm25, 1),
            "pm10": round(h.pm10, 1),
            "no2": round(h.no2, 1),
            "o3": round(h.o3, 1),
        }
        imputed: list[str] = []
        for col in cols:
            if rng.random() < 0.03:
                raw[col] = None
        if rng.random() < 0.02:
            candidates = [col for col in cols if raw[col] is not None and col != "aqi"]
            imputed = sorted(rng.sample(candidates, 1))
        for col in cols:
            if raw[col] is not None:
                present[col] += 1
        obs.append(
            HistoricalObservation(
                observed_at=DEMO_NOW + timedelta(hours=k),
                provider=provider,
                imputed_fields=imputed,
                **raw,
            )
        )  # type: ignore[arg-type]
    n = len(obs)
    feats = {col: round(100 * present[col] / n, 1) for col in cols}
    aq_native = cl.aqi_scale == "aqicn_reported"
    quality = [
        SourceQuality(
            provider="OpenWeather",
            source_kind="model_estimate",  # type: ignore[arg-type]
            completeness_pct=round(97.0 + rng.random(), 1),
            rejected_pct=0.4,
            median_latency_min=2.1,
            records=counts["OpenWeather"],
        ),
        SourceQuality(
            provider="AQICN",
            source_kind="station_measurement",  # type: ignore[arg-type]
            completeness_pct=round(88 + rng.random() * 3, 1) if aq_native else 0.0,
            rejected_pct=1.8 if aq_native else 100.0,
            median_latency_min=4.5 if aq_native else None,
            records=int(n * 0.89) if aq_native else 0,
        ),
        SourceQuality(
            provider="Open-Meteo",
            source_kind="reanalysis",  # type: ignore[arg-type]
            completeness_pct=99.2,
            rejected_pct=0.1,
            median_latency_min=None,
            records=counts["Open-Meteo"],
        ),
    ]
    partial = c.lifecycle == "insufficient_data"
    return HistoricalAnalytics(
        city_id=city_id,
        availability=Availability(
            state="partial",
            reason=f"Only {n} h of history; {720} h required before models can be trained.",
        )
        if partial
        else Availability(state="available"),
        origin="demo",
        aqi_scale=cl.aqi_scale,  # type: ignore[arg-type]
        start=obs[0].observed_at,
        end=obs[-1].observed_at,
        observations=obs,
        feature_availability_pct=feats,
        source_quality=quality,
        min_required_hours=720,
    )


# ----------------------------------------------------------------------------- model performance

FAMILIES = ("seasonal_naive", "sarimax", "random_forest", "lstm")
_FAM_MULT = {"seasonal_naive": 1.9, "sarimax": 1.35, "random_forest": 1.0, "lstm": 1.04}


def _fam_mult(family: str, out: Output) -> float:
    if family == "lstm" and out in LSTM_CHAMPIONS:
        return 0.95
    if family == "random_forest" and out in LSTM_CHAMPIONS:
        return 1.05
    return _FAM_MULT[family]


def _version_for(family: str, out: Output) -> str:
    if family == champion_family(out):
        return version_name(family, out, 3)
    if family == challenger_family(out):
        return version_name(family, out, 2)
    return version_name(family, out, 1)


# Seasonal-naive (same hour yesterday) error is roughly flat across lead times, while learned
# models degrade with horizon. Levels are relative to the champion's +1h error, chosen so the
# demo shows realistic limits: UV and precipitation lose to the baseline at long horizons.
SN_LEVEL: dict[Output, float] = {
    Output.AQI: 2.6,
    Output.TEMPERATURE: 2.9,
    Output.PRECIPITATION: 2.0,
    Output.RAIN_PROBABILITY: 2.3,
    Output.HUMIDITY: 2.7,
    Output.UV: 1.7,
    Output.WIND_SPEED: 2.4,
    Output.WIND_DIRECTION: 2.2,
}


def _err(out: Output, family: str, h: int, jitter: float = 1.0) -> float:
    if family == "seasonal_naive":
        return BASE_ERR[out] * SN_LEVEL[out] * jitter
    return BASE_ERR[out] * _fam_mult(family, out) * (0.6 + 0.4 * math.sqrt(h)) * jitter


def has_models(city_id: str) -> bool:
    c = _ALL.get(city_id)
    return bool(c and c.registered and c.has_models)


@lru_cache(maxsize=16)
def build_model_performance(city_id: str) -> ModelPerformance:
    c = _ALL[city_id]
    rng = _seed(city_id, "models")
    ow = c.climate is not None and c.climate.aqi_scale == "openweather_1_to_5"
    metrics: list[ModelMetric] = []
    for out in OUTPUTS:
        sigma = 0.9 if (out is Output.AQI and ow) else OUT_SIGMA[out]
        for fam in FAMILIES:
            ver = _version_for(fam, out)
            for h in range(1, 25):
                e = _err(out, fam, h, 1 + rng.uniform(-0.04, 0.04))
                if out is Output.AQI and ow:
                    e = e / 6.0 * 0.4
                n = 1400 + rng.randrange(-60, 60)
                if out is Output.RAIN_PROBABILITY:
                    metrics.append(
                        ModelMetric(
                            model_family=fam,
                            model_version=ver,
                            output=out,  # type: ignore[arg-type]
                            horizon_hours=h,
                            brier=round(min(e, 0.25), 4),
                            n_samples=n,
                        )
                    )
                elif out is Output.WIND_DIRECTION:
                    metrics.append(
                        ModelMetric(
                            model_family=fam,
                            model_version=ver,
                            output=out,  # type: ignore[arg-type]
                            horizon_hours=h,
                            circular_mae_deg=round(min(e, 120.0), 2),
                            n_samples=n,
                        )
                    )
                else:
                    r2 = _clamp(1 - (e / sigma) ** 2, -0.5, 0.995)
                    metrics.append(
                        ModelMetric(
                            model_family=fam,
                            model_version=ver,
                            output=out,  # type: ignore[arg-type]
                            horizon_hours=h,
                            rmse=round(e, 3),
                            mae=round(0.78 * e, 3),
                            r2=round(r2, 3),
                            n_samples=n,
                        )
                    )
    versions: list[ModelVersionInfo] = []
    for out in OUTPUTS:
        end_c = DEMO_NOW - timedelta(days=10)
        specs = (
            ("champion", champion_family(out), 3, end_c),
            ("challenger", challenger_family(out), 2, DEMO_NOW - timedelta(days=3)),
            ("retired", champion_family(out), 2, DEMO_NOW - timedelta(days=17)),
        )
        for role, fam, n, end in specs:
            versions.append(
                ModelVersionInfo(
                    model_family=fam,
                    model_version=version_name(fam, out, n),
                    output=out,  # type: ignore[arg-type]
                    role=role,
                    training_start=end - timedelta(days=60),
                    training_end=end,  # type: ignore[arg-type]
                    feature_version=FEATURE_VERSION,
                    registered_at=end + timedelta(hours=2),
                    # A freshly registered UV challenger is still awaiting validation.
                    validation_status=(
                        "pending" if role == "challenger" and out is Output.UV else "passed"
                    ),
                )
            )
    history: list[TrainingHistoryPoint] = []
    for out in OUTPUTS:
        for ep in range(1, 41):
            tr = 0.9 * math.exp(-ep / 9) + 0.12 + rng.gauss(0, 0.006)
            va = tr * 1.06 + 0.03 + rng.gauss(0, 0.01)
            history.append(
                TrainingHistoryPoint(
                    model_family="lstm",
                    output=out,
                    epoch=ep,
                    train_loss=round(tr, 4),
                    validation_loss=round(max(va, tr + 0.005), 4),
                )
            )
    preds: list[PredictionSample] = []
    for out in OUTPUTS:
        fam = champion_family(out)
        for h in (1, 6, 24):
            e = _err(out, fam, h)
            if out is Output.AQI and ow:
                e = e / 6.0 * 0.4
            for k in range(-119, 1):
                row = hour_at(city_id, k)
                if out is Output.RAIN_PROBABILITY:
                    actual = 100.0 if row.precip > 0.1 else 0.0
                    pred = _clamp(row.rain_p + rng.gauss(0, 100 * e), 0, 100)
                elif out is Output.WIND_DIRECTION:
                    actual = float(value_of(row, out))
                    pred = (actual + rng.gauss(0, e * 1.25)) % 360
                else:
                    actual = value_of(row, out)
                    pred = actual + rng.gauss(0, e)
                    if out is Output.AQI and ow:
                        pred = _clamp(round(pred), 1, 5)
                    elif out not in (Output.TEMPERATURE,):
                        pred = max(0.0, pred)
                    if out is Output.HUMIDITY:
                        pred = min(100.0, pred)
                preds.append(
                    PredictionSample(
                        model_family=fam,
                        output=out,
                        horizon_hours=h,  # type: ignore[arg-type]
                        valid_at=DEMO_NOW + timedelta(hours=k),
                        actual=round(actual, 2),
                        predicted=round(
                            pred if out is not Output.WIND_DIRECTION else pred % 360, 2
                        ),
                    )
                )
    return ModelPerformance(
        city_id=city_id,
        availability=Availability(state="available"),
        origin="demo",
        metrics=metrics,
        versions=versions,
        history=history,
        predictions=preds,
    )


# ----------------------------------------------------------------------------- explanations

FEATURES: dict[Output, tuple[str, ...]] = {
    Output.TEMPERATURE: (
        "temperature_c_lag_1h",
        "temperature_c_lag_24h",
        "hour_sin",
        "hour_cos",
        "humidity_pct_lag_1h",
        "pressure_hpa",
        "wind_u_lag_1h",
        "wind_v_lag_1h",
        "cloud_pct",
        "pm25_lag_1h",
        "doy_sin",
        "temperature_c_roll_mean_6h",
    ),
    Output.AQI: (
        "pm25_lag_1h",
        "pm10_lag_1h",
        "aqi_lag_1h",
        "aqi_lag_24h",
        "hour_sin",
        "hour_cos",
        "wind_speed_kmh_lag_1h",
        "humidity_pct_lag_1h",
        "temperature_c_lag_1h",
        "precipitation_mm_roll_sum_6h",
        "pm25_roll_mean_6h",
        "doy_sin",
    ),
    Output.PRECIPITATION: (
        "precipitation_mm_lag_1h",
        "humidity_pct_lag_1h",
        "cloud_pct",
        "rain_probability_pct_lag_1h",
        "pressure_hpa",
        "temperature_c_lag_1h",
        "wind_speed_kmh_lag_1h",
        "hour_sin",
        "hour_cos",
        "precipitation_mm_roll_sum_6h",
        "humidity_pct_lag_24h",
        "doy_sin",
    ),
    Output.RAIN_PROBABILITY: (
        "cloud_pct",
        "humidity_pct_lag_1h",
        "pressure_hpa",
        "precipitation_mm_lag_1h",
        "rain_probability_pct_lag_1h",
        "wind_speed_kmh_lag_1h",
        "temperature_c_lag_1h",
        "hour_sin",
        "hour_cos",
        "precipitation_mm_roll_sum_6h",
        "wind_u_lag_1h",
        "doy_sin",
    ),
    Output.HUMIDITY: (
        "humidity_pct_lag_1h",
        "temperature_c_lag_1h",
        "humidity_pct_lag_24h",
        "hour_cos",
        "hour_sin",
        "cloud_pct",
        "pressure_hpa",
        "precipitation_mm_lag_1h",
        "wind_speed_kmh_lag_1h",
        "temperature_c_roll_mean_6h",
        "humidity_pct_roll_mean_6h",
        "doy_sin",
    ),
    Output.UV: (
        "hour_sin",
        "hour_cos",
        "cloud_pct",
        "uv_index_lag_1h",
        "uv_index_lag_24h",
        "doy_sin",
        "doy_cos",
        "humidity_pct_lag_1h",
        "pm25_lag_1h",
        "precipitation_mm_lag_1h",
        "temperature_c_lag_1h",
        "pressure_hpa",
    ),
    Output.WIND_SPEED: (
        "wind_speed_kmh_lag_1h",
        "wind_speed_kmh_lag_24h",
        "pressure_hpa",
        "hour_sin",
        "hour_cos",
        "temperature_c_lag_1h",
        "wind_u_lag_1h",
        "wind_v_lag_1h",
        "cloud_pct",
        "wind_speed_kmh_roll_mean_6h",
        "humidity_pct_lag_1h",
        "doy_sin",
    ),
}
_VAR_ATTR = {
    "temperature_c": "temp",
    "humidity_pct": "hum",
    "precipitation_mm": "precip",
    "rain_probability_pct": "rain_p",
    "uv_index": "uv",
    "wind_speed_kmh": "wind",
    "pm25": "pm25",
    "pm10": "pm10",
    "aqi": "aqi",
    "wind_direction_deg": "wdir",
}
_FEAT_RE = re.compile(r"^(?P<var>[a-z0-9_]+?)_(?P<kind>lag|roll_mean|roll_sum)_(?P<n>\d+)h$")


def feature_value(name: str, city_id: str, k: int) -> float:
    """Synthetic but consistent value of feature ``name`` as known at hour offset ``k``."""
    c = _ALL[city_id]
    h = hour_at(city_id, k)
    if name in ("hour_sin", "hour_cos"):
        a = 2 * math.pi * h.local_hour / 24
        return math.sin(a) if name == "hour_sin" else math.cos(a)
    if name in ("doy_sin", "doy_cos"):
        a = 2 * math.pi * (DEMO_NOW + timedelta(hours=k)).timetuple().tm_yday / 365
        return math.sin(a) if name == "doy_sin" else math.cos(a)
    if name == "cloud_pct":
        return 100 * h.cloud
    if name == "pressure_hpa":
        return 1012 + 9 * math.sin(k / 41.0 + zlib.crc32(c.city_id.encode()) % 7) - 4 * h.cloud
    if name in ("wind_u_lag_1h", "wind_v_lag_1h"):
        a = math.radians(h.wdir)
        return -h.wind * (math.sin(a) if name == "wind_u_lag_1h" else math.cos(a))
    m = _FEAT_RE.match(name)
    if m and m["var"] in _VAR_ATTR:
        attr = _VAR_ATTR[m["var"]]
        n = int(m["n"])
        if m["kind"] == "lag":
            return float(getattr(hour_at(city_id, k - n + 1), attr))
        vals = [float(getattr(hour_at(city_id, k - i), attr)) for i in range(n)]
        return sum(vals) / n if m["kind"] == "roll_mean" else sum(vals)
    return 0.0


@lru_cache(maxsize=16)
def build_explanations(city_id: str, output: Output) -> ExplanationBundle:
    c = _ALL[city_id]
    if output is Output.WIND_DIRECTION:
        return ExplanationBundle(
            city_id=city_id,
            output=output,
            availability=Availability(
                state="unavailable", reason="Explanation method unsupported for this output."
            ),
            origin="demo",
            unsupported_note="Circular target: SHAP on sine/cosine components is not yet supported",
        )
    rng = _seed(city_id, "shap", output.value)
    feats = FEATURES[output]
    sigma = (
        0.9
        if (output is Output.AQI and c.climate and c.climate.aqi_scale == "openweather_1_to_5")
        else OUT_SIGMA[output]
    )
    imps = [0.5 * sigma * 0.78**j * (1 + rng.uniform(-0.05, 0.05)) for j in range(len(feats))]
    glob = [
        FeatureImportance(feature=f, importance=round(i, 4))
        for f, i in zip(feats, imps, strict=True)
    ]
    samples: list[ShapSample] = []
    dependence: list[DependencePoint] = []
    ks = [rng.randrange(-HIST_H + 30, 1) for _ in range(150)]
    for j, f in enumerate(feats[:10]):
        raw = [feature_value(f, city_id, k) for k in ks]
        lo, hi = min(raw), max(raw)
        span = (hi - lo) or 1.0
        sign = -1.0 if f in ("hour_cos", "wind_v_lag_1h") else 1.0
        for v in raw:
            norm = (v - lo) / span
            shap = sign * imps[j] * math.tanh(2.2 * (norm - 0.5)) * 1.4 + rng.gauss(
                0, imps[j] * 0.18
            )
            samples.append(
                ShapSample(feature=f, shap_value=round(shap, 4), feature_value_norm=round(norm, 4))
            )
            if j < 3:
                dependence.append(
                    DependencePoint(feature=f, feature_value=round(v, 3), shap_value=round(shap, 4))
                )
    series = build_forecast(city_id).series.get(output)
    base_hist = [value_of(hour_at(city_id, k), output) for k in range(-HIST_H + 1, 1)]
    base = round(sum(base_hist) / len(base_hist), 4)
    k0 = _koff(forecast_origin(c) or DEMO_NOW)
    preds: list[PredictionExplanation] = []
    for n in range(1, 25):
        pred = round(series.forecast[n - 1].value or base, 4) if series else base
        delta = pred - base
        weights = []
        for f, i in zip(feats, imps, strict=True):
            lagish = "lag_1h" in f or "roll" in f
            weights.append(i * (math.exp(-n / 20) if lagish else 0.4 + n / 30))
        contribs: list[float] = [0.0]
        for j in range(1, len(feats)):
            noise = rng.gauss(0, 0.35 * weights[j])
            contribs.append(0.12 * delta * weights[j] / (sum(weights) or 1) * 6 + noise)
        contribs[0] = delta - sum(contribs[1:])
        preds.append(
            PredictionExplanation(
                valid_at=DEMO_NOW + timedelta(hours=k0 + n),
                horizon_hours=n,
                base_value=base,
                predicted_value=pred,
                contributions=[
                    FeatureContribution(
                        feature=f,
                        feature_value=round(feature_value(f, city_id, k0), 3),
                        contribution=cv,
                    )
                    for f, cv in zip(feats, contribs, strict=True)
                ],
            )
        )
    return ExplanationBundle(
        city_id=city_id,
        output=output,
        availability=Availability(state="available"),
        origin="demo",
        model_family="random_forest",
        model_version=champion_version(output),
        feature_version=FEATURE_VERSION,
        method="TreeSHAP",
        created_at=DEMO_NOW - timedelta(days=10) + timedelta(hours=3),
        run_id=f"expl-{c.slug}-{output.value}-v3",
        global_importance=glob,
        shap_samples=samples,
        dependence=dependence,
        predictions=preds,
    )


# ----------------------------------------------------------------------------- drift


def _ks(a: list[float], b: list[float]) -> float:
    a, b = sorted(a), sorted(b)
    i = j = 0
    d = 0.0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            i += 1
        else:
            j += 1
        d = max(d, abs(i / len(a) - j / len(b)))
    return d


_DIST = (
    ("temperature_c_lag_1h", "temp", 1.0),
    ("humidity_pct_lag_1h", "hum", 2.5),
    ("wind_speed_kmh_lag_1h", "wind", 0.6),
    ("pm25_lag_1h", "pm25", 1.0),
)


@lru_cache(maxsize=16)
def build_drift(city_id: str) -> DriftSummary:
    c = _ALL[city_id]
    rng = _seed(city_id, "drift")
    tl = timeline(city_id)
    dists: list[FeatureDistribution] = []
    for feat, attr, shift in _DIST:
        ref_pool = [float(getattr(h, attr)) for h in tl[HIST_H - 24 * 37 : HIST_H - 24 * 7]]
        mu = sum(ref_pool) / len(ref_pool)
        sd = (sum((x - mu) ** 2 for x in ref_pool) / len(ref_pool)) ** 0.5 or 1.0
        s = {"demo-london-gb": 0.3}.get(city_id, 0.12) * shift / max(shift, 1.0)
        ref = [round(rng.gauss(mu, sd), 2) for _ in range(400)]
        rec = [
            round(rng.gauss(mu + s * sd * (1 if feat.startswith("temp") else 0.5), sd), 2)
            for _ in range(150)
        ]
        if attr in ("hum",):
            ref = [_clamp(x, 0, 100) for x in ref]
            rec = [_clamp(x, 0, 100) for x in rec]
        if attr in ("wind", "pm25"):
            ref = [max(0.0, x) for x in ref]
            rec = [max(0.0, x) for x in rec]
        dists.append(
            FeatureDistribution(
                feature=feat, reference=ref, recent=rec, ks_statistic=round(_ks(ref, rec), 3)
            )
        )
    ks_latest = dists[0].ks_statistic or 0.1
    short_history = city_id == "demo-tokyo-jp"
    matured = 40 if short_history else {"demo-london-gb": 336}.get(city_id, 168)
    checks: list[DriftCheckView] = []
    crossing = {
        "demo-london-gb": (4, "ks:temperature_c_lag_1h", "rr-london-temp-001"),
        "demo-lahore-pk": (1, "ks:pm25_lag_1h", "rr-lahore-aqi-001"),
    }.get(city_id)
    for i in range(30):
        at = DEMO_NOW - timedelta(days=i, minutes=15)
        run = f"drift-{c.slug}-{at:%Y%m%d}"
        feat_key = "ks:temperature_c_lag_1h"
        score = round(rng.uniform(0.07, 0.17), 3)
        status = "stable"
        req = None
        out_f = Output.TEMPERATURE
        if crossing and i == crossing[0]:
            feat_key = crossing[1]
            score, status, req = round(rng.uniform(0.29, 0.33), 3), "drift", crossing[2]
            out_f = Output.AQI if "pm25" in feat_key else Output.TEMPERATURE
        elif i == 0:
            score = ks_latest
        checks.append(
            DriftCheckView(
                run_id=run,
                checked_at=at,
                kind="feature",
                metric_key=feat_key,
                output=out_f,
                sample_count=150,
                score=score,
                threshold=0.25,
                status=status,
                retraining_request_id=req,
            )
        )  # type: ignore[arg-type]
        if short_history:
            if i < 5:
                checks.append(
                    DriftCheckView(
                        run_id=run,
                        checked_at=at,
                        kind="performance",
                        metric_key="mae_ratio:temperature_c",
                        output=Output.TEMPERATURE,
                        sample_count=max(0, 40 - 8 * i),
                        score=None,
                        threshold=0.20,
                        status="insufficient_data",
                    )
                )
        else:
            checks.append(
                DriftCheckView(
                    run_id=run,
                    checked_at=at,
                    kind="performance",
                    metric_key="mae_ratio:temperature_c",
                    output=Output.TEMPERATURE,
                    sample_count=matured,
                    score=round(rng.uniform(0.03, 0.14), 3),
                    threshold=0.20,
                    status="stable",
                )
            )
    checks.sort(key=lambda x: x.checked_at, reverse=True)
    retraining: list[RetrainingEvent] = []
    cooldown = None
    if city_id == "demo-london-gb":
        req_at = DEMO_NOW - timedelta(days=4, hours=2)
        done = req_at + timedelta(hours=3)
        retraining.append(
            RetrainingEvent(
                request_id="rr-london-temp-001",
                requested_at=req_at,
                output=Output.TEMPERATURE,
                reason="Feature drift: KS 0.31 on temperature_c_lag_1h exceeded 0.25",
                status="completed",
                previous_version="rf-temperature_c-v2",
                new_version="rf-temperature_c-v3",
                completed_at=done,
                promoted=True,
            )
        )
        cooldown = done + timedelta(hours=168)
    elif city_id == "demo-lahore-pk":
        prev_done = DEMO_NOW - timedelta(days=5)
        cooldown = prev_done + timedelta(hours=168)
        retraining.append(
            RetrainingEvent(
                request_id="rr-lahore-aqi-001",
                requested_at=DEMO_NOW - timedelta(days=1, hours=1),
                output=Output.AQI,
                reason="Feature drift: KS 0.29 on pm25_lag_1h; skipped, retraining cooldown active",
                status="cooldown_skipped",
            )
        )
    ref_err = round(0.86 + rng.uniform(0, 0.08), 3)
    return DriftSummary(
        city_id=city_id,
        availability=Availability(state="available"),
        origin="demo",
        data_drift_status="stable",
        model_drift_status="insufficient_data" if short_history else "stable",
        error_metric="MAE (temperature_c)",
        recent_error=round(ref_err * 1.06, 3),
        reference_error=ref_err,
        matured_samples=matured,
        min_matured_samples=72,
        cooldown_until=cooldown,
        checks=checks,
        retraining=retraining,
        distributions=dists,
    )


# ----------------------------------------------------------------------------- agents

_AGENT_ORDER = ("forecast", "alert", "weather_report", "drift")
_ACTIVITY_CITIES = (
    "demo-lahore-pk",
    "demo-london-gb",
    "demo-newyork-us",
    "demo-tokyo-jp",
    "demo-toronto-ca",
)
# Minutes before the run reference time at which each agent last decided (sequential graph).
_AGENT_OFFSET_MIN = {"forecast": 12, "alert": 11, "weather_report": 10, "drift": 9}
# Per-report LLM attempt plans ("status[:safe_error_code]"). A failed provider call or a rejected
# candidate leaves the deterministic wording in place; failed attempts may be retried once.
_LLM_PLANS = (
    ("success",),
    ("success",),
    ("failed:rate_limited", "success"),
    ("success",),
    ("fallback:invalid_candidate",),
    ("success",),
    ("failed:timeout", "success"),
    ("success",),
)
_DECISION = {
    "forecast_published": "Published 24-horizon forecast for 8 outputs from the champion models.",
    "forecast_failed": "Forecast run aborted: provider data unavailable; cached forecast kept.",
    "alert_emitted": "Alert emitted by rule {rule}: forecast exceeded the configured threshold.",
    "alert_deduplicated": "Alert for rule {rule} suppressed: identical alert already active.",
    "report_generated": "Weather report generated for the next 24 hours.",
    "report_skipped": "Report skipped: no daily trigger and no new or escalated alert.",
    "drift_stable": "Drift checks stable: KS and error ratio below policy thresholds.",
    "retrain_requested": "Retraining requested after feature drift crossed the KS threshold.",
    "cooldown_skipped": "Retraining skipped: cooldown from the previous retraining is active.",
}


@lru_cache(maxsize=16)
def _agent_data() -> tuple[tuple[tuple[str, AgentEvent], ...], tuple[tuple[str, LlmCall], ...]]:
    rng = _seed("agents")
    events: list[tuple[str, AgentEvent]] = []
    llm: list[tuple[str, LlmCall]] = []
    for cid in _ACTIVITY_CITIES:
        c = _ALL[cid]
        scen = SCENARIOS.get(cid, ())
        for i in range(4):
            t = DEMO_NOW - timedelta(hours=12 * i)
            run = f"agrun-{c.slug}-{_stamp(t)}"
            failed_fc = cid == "demo-toronto-ca" and i < 2

            def add(
                agent: str,
                dtype: str,
                rule: str,
                outcome: str,
                status: str,
                dur: float,
                *,
                _run: str = run,
                _t: datetime = t,
                _cid: str = cid,
            ) -> None:
                text = _DECISION[dtype].format(rule=rule)
                events.append(
                    (
                        _cid,
                        AgentEvent(
                            decided_at=_t - timedelta(minutes=_AGENT_OFFSET_MIN[agent]),
                            run_id=_run,
                            city_id=_cid,
                            agent=agent,  # type: ignore[arg-type]
                            decision_type=dtype,
                            rule_id=rule,
                            decision=text,
                            outcome=outcome,
                            status=status,
                            duration_ms=round(dur, 1),
                        ),
                    )
                )  # type: ignore[arg-type]

            if failed_fc:
                add(
                    "forecast",
                    "forecast_failed",
                    "provider_outage",
                    "failed",
                    "failed",
                    rng.uniform(4000, 9000),
                )
                continue
            add(
                "forecast",
                "forecast_published",
                "champion_inference",
                "published",
                "completed",
                rng.uniform(900, 2400),
            )
            emitted = bool(scen) and (i % 2 == 0)
            rule = scen[i % len(scen)][0] if scen else "none"
            add(
                "alert",
                "alert_emitted" if emitted else "alert_deduplicated",
                rule,
                "emitted" if emitted else "deduplicated",
                "completed" if emitted else "skipped",
                rng.uniform(40, 160),
            )
            generated = emitted or i == 1
            add(
                "weather_report",
                "report_generated" if generated else "report_skipped",
                "daily_report" if i == 1 else "alert_report",
                "generated" if generated else "skipped",
                "completed" if generated else "skipped",
                rng.uniform(2200, 5200) if generated else rng.uniform(5, 20),
            )
            if generated:
                plan = _LLM_PLANS[(_ACTIVITY_CITIES.index(cid) * 5 + i) % len(_LLM_PLANS)]
                report_at = t - timedelta(minutes=_AGENT_OFFSET_MIN["weather_report"])
                for attempt, step in enumerate(plan):
                    status, _, code = step.partition(":")
                    timeout = code == "timeout"
                    rate_limited = code == "rate_limited"
                    llm.append(
                        (
                            cid,
                            LlmCall(
                                called_at=report_at + timedelta(seconds=2 + attempt * 9),
                                run_id=run,
                                provider="Groq",
                                model=LLM_MODEL,
                                latency_ms=round(
                                    rng.uniform(7800, 8200)
                                    if timeout
                                    else rng.uniform(120, 340)
                                    if rate_limited
                                    else rng.uniform(600, 3800),
                                    0,
                                ),
                                prompt_tokens=None
                                if (timeout or rate_limited)
                                else rng.randrange(1100, 2300),
                                completion_tokens=None
                                if (timeout or rate_limited)
                                else rng.randrange(220, 640),
                                status=status,  # type: ignore[arg-type]
                                safe_error_code=code or None,
                            ),
                        )
                    )
            if cid == "demo-london-gb" and i == 2:
                add(
                    "drift",
                    "retrain_requested",
                    "drift_ks",
                    "retraining_requested",
                    "completed",
                    rng.uniform(200, 600),
                )
            elif cid == "demo-lahore-pk" and i == 0:
                add(
                    "drift",
                    "cooldown_skipped",
                    "retrain_cooldown",
                    "cooldown_skipped",
                    "skipped",
                    rng.uniform(40, 90),
                )
            else:
                add(
                    "drift",
                    "drift_stable",
                    "drift_ks",
                    "stable",
                    "completed",
                    rng.uniform(180, 520),
                )
    events.sort(key=lambda e: (e[1].decided_at, _AGENT_ORDER.index(e[1].agent)), reverse=True)
    llm.sort(key=lambda e: e[1].called_at, reverse=True)
    return tuple(events), tuple(llm)


def build_agent_activity(city_id: str | None) -> AgentActivity:
    all_events, all_llm = _agent_data()
    ev = [e for cid, e in all_events if city_id is None or cid == city_id]
    if not ev:
        return AgentActivity(
            availability=Availability(
                state="not_initialized", reason="No agent runs recorded for this city yet."
            ),
            origin="demo",
            statuses=[AgentStatus(agent=a) for a in _AGENT_ORDER],  # type: ignore[arg-type]
        )
    runs = {e.run_id for e in ev}
    calls = [call for cid, call in all_llm if call.run_id in runs]
    statuses: list[AgentStatus] = []
    for a in _AGENT_ORDER:
        mine = [e for e in ev if e.agent == a]
        last = mine[0]
        recent = [e for e in mine if e.decided_at > DEMO_NOW - timedelta(hours=24)]
        statuses.append(
            AgentStatus(
                agent=a,
                last_run_at=last.decided_at,
                last_outcome=last.status,  # type: ignore[arg-type]
                runtime_ms=last.duration_ms,
                calls_24h=len(recent),
                failures_24h=sum(e.status == "failed" for e in recent),
            )
        )
    latest_run = ev[0].run_id
    last = {e.agent: e for e in ev if e.run_id == latest_run}
    failed = "forecast" in last and last["forecast"].status == "failed"

    def node(nid: str, label: str, agent: str | None) -> GraphNode:
        e = last.get(agent) if agent else None
        if e is None:
            return GraphNode(
                node_id=nid, label=label, kind="agent", status="skipped" if failed else "idle"
            )
        return GraphNode(
            node_id=nid, label=label, kind="agent", status=e.status, duration_ms=e.duration_ms
        )

    rep = last.get("weather_report")
    went_report = bool(rep and rep.status == "completed")
    nodes = [
        GraphNode(node_id="start", label="Start", kind="terminal", status="completed"),
        node("forecast", "Forecast agent", "forecast"),
        node("alert", "Alert agent", "alert"),
        GraphNode(
            node_id="route",
            label="Daily or new/escalated alert?",
            kind="router",
            status="skipped" if failed else "completed",
            duration_ms=None if failed else 3.0,
        ),
        node("weather_report", "Weather report agent", "weather_report"),
        node("drift", "Drift agent", "drift"),
        GraphNode(
            node_id="end", label="End", kind="terminal", status="failed" if failed else "completed"
        ),
    ]
    t = None if failed else True
    edges = [
        GraphEdge(source="start", target="forecast", taken=True),
        GraphEdge(source="forecast", target="alert", taken=t),
        GraphEdge(source="alert", target="route", taken=t),
        GraphEdge(
            source="route",
            target="weather_report",
            label="yes",
            conditional=True,
            taken=None if failed else went_report,
        ),
        GraphEdge(
            source="route",
            target="drift",
            label="no",
            conditional=True,
            taken=None if failed else not went_report,
        ),
        GraphEdge(source="weather_report", target="drift", taken=None if failed else went_report),
        GraphEdge(source="drift", target="end", taken=t),
    ]
    return AgentActivity(
        availability=Availability(state="available"),
        origin="demo",
        last_run_id=latest_run,
        statuses=statuses,
        events=ev,
        graph_nodes=nodes,
        graph_edges=edges,
        llm_calls=calls,
    )


# ----------------------------------------------------------------------------- system health


@lru_cache(maxsize=16)
def build_health() -> SystemHealth:
    rng = _seed("health")
    now = DEMO_NOW
    prov = [
        ProviderHealth(
            provider="OpenWeather",
            status="operational",
            latency_ms=214,
            last_success_at=now - timedelta(minutes=2),
            failure_rate_pct=0.8,
            requests_24h=1380,
            quota_note="Within configured request budget",
        ),
        ProviderHealth(
            provider="AQICN",
            status="degraded",
            latency_ms=640,
            last_success_at=now - timedelta(minutes=9),
            failure_rate_pct=6.5,
            requests_24h=410,
            quota_note="No nearby station for some cities (e.g. Lahore); "
            "OpenWeather index used instead",
        ),
        ProviderHealth(
            provider="Open-Meteo",
            status="operational",
            latency_ms=158,
            last_success_at=now - timedelta(minutes=3),
            failure_rate_pct=0.3,
            requests_24h=520,
            quota_note="Non-commercial free tier",
        ),
        ProviderHealth(
            provider="Hopsworks",
            status="operational",
            latency_ms=420,
            last_success_at=now - timedelta(minutes=5),
            failure_rate_pct=0.5,
            requests_24h=260,
        ),
        ProviderHealth(
            provider="Groq",
            status="operational",
            latency_ms=1650,
            last_success_at=now - timedelta(minutes=47),
            failure_rate_pct=9.1,
            requests_24h=33,
            quota_note="free tier",
        ),
    ]
    jobs = (
        ("ingestion", 5),
        ("features", 12),
        ("inference", 8),
        ("agents", 12),
        ("drift", 24),
        ("training", 72),
    )
    runs: list[PipelineRun] = []
    n = 0
    for job, every in jobs:
        for i in range(72 // every + (1 if job == "training" else 0)):
            if n >= 40:
                break
            start = now - timedelta(hours=every * i + (0.0 if i else 0.2))
            status = "succeeded"
            fails = 0
            if rng.random() < 0.1:
                status, fails = "partial", rng.randrange(1, 3)
            elif rng.random() < 0.05:
                status, fails = "failed", 1
            if i == 0 and job == "ingestion":
                status, fails = "running", 0
            dur = timedelta(minutes=rng.uniform(1, 9 if job != "training" else 40))
            runs.append(
                PipelineRun(
                    run_id=f"{job}-{_stamp(start)}-{rng.randrange(1000):03d}",
                    job_type=job,  # type: ignore[arg-type]
                    started_at=start,
                    completed_at=None if status == "running" else start + dur,
                    status=status,
                    cities=len(_REGISTERED),
                    records=rng.randrange(200, 2600),  # type: ignore[arg-type]
                    failures=fails,
                )
            )
            n += 1
    runs.sort(key=lambda r: r.started_at, reverse=True)
    managed = sum(c.mode == "managed" for c in _REGISTERED)
    trained = sum(c.has_models for c in _REGISTERED)
    templates = (
        ("ingestion", "INFO", "Ingestion cycle completed for {n} cities"),
        ("ingestion", "WARNING", "OpenWeather request retried after rate limit (attempt 2 of 3)"),
        ("ingestion", "WARNING", "AQICN station unavailable; city skipped for this cycle"),
        ("cache", "INFO", "Cache entry refreshed for city"),
        ("cache", "INFO", "Stale entry served within TTL while refresh is in progress"),
        ("cache", "DEBUG", "Expired entries evicted: {n}"),
        ("forecast_agent", "INFO", "Forecast published for 8 outputs, 24 horizons"),
        ("forecast_agent", "ERROR", "Forecast aborted: observation provider unavailable"),
        ("alert_agent", "INFO", "Alert rule evaluation finished; {n} rules matched"),
        ("alert_agent", "INFO", "Duplicate alert suppressed by idempotency key"),
        ("report_agent", "INFO", "Weather report generated"),
        ("report_agent", "WARNING", "LLM candidate rejected by validation; deterministic fallback"),
        ("drift_agent", "INFO", "Drift checks stable"),
        ("drift_agent", "WARNING", "Insufficient matured samples for performance drift check"),
        ("hopsworks", "INFO", "Feature group read completed"),
        ("hopsworks", "WARNING", "Feature store request slow; completed after retry"),
        ("groq", "WARNING", "Rate limited; honoring Retry-After before the next attempt"),
        ("groq", "INFO", "Completion received within latency budget"),
    )
    cities = [c.city_id for c in _REGISTERED]
    logs: list[LogEntry] = []
    for i in range(80):
        comp, lvl, msg = templates[(i * 7 + rng.randrange(3)) % len(templates)]
        logs.append(
            LogEntry(
                at=now - timedelta(minutes=17 * i + rng.randrange(10)),
                level=lvl,  # type: ignore[arg-type]
                component=comp,
                message=msg.format(n=rng.randrange(1, 9)),
                city_id=rng.choice(cities) if rng.random() < 0.6 else None,
                run_id=runs[i % len(runs)].run_id if rng.random() < 0.4 else None,
            )
        )
    return SystemHealth(
        availability=Availability(state="available"),
        origin="demo",
        providers=prov,
        pipeline_runs=runs,
        cache=CacheStats(
            hits=4120, misses=380, stale_served=41, expired_entries=17, entries=22, capacity=256
        ),
        logs=logs,
        managed_cities=managed,
        on_demand_cities=len(_REGISTERED) - managed,
        forecast_freshness_min=14.0,
        training_status=f"Training idle in demonstration mode; {trained} of "
        f"{len(_REGISTERED)} registered cities have trained models.",
    )


# ----------------------------------------------------------------------------- cache


def _cs(
    c: CityDef,
    product: str,
    provider: str,
    state: str,
    g: datetime | None,
    policy: str,
    *,
    version: str | None = None,
    note: str | None = None,
) -> CacheStatus:
    fresh, ttl = CACHE_POLICY[policy]
    return CacheStatus(
        city_id=c.city_id,
        state=state,
        product=product,  # type: ignore[arg-type]
        provider=provider,
        origin="demo",
        model_version=version,
        generated_at=g,
        last_updated_at=g,
        fresh_until=None if g is None else g + timedelta(seconds=fresh),
        expires_at=None if g is None else g + timedelta(seconds=ttl),
        note=note,
    )


@lru_cache(maxsize=16)
def build_cache(city_id: str) -> tuple[CacheStatus, ...]:
    c = _ALL[city_id]
    if not c.registered:
        return tuple(
            CacheStatus(
                city_id=city_id,
                state="unavailable",
                product=p,  # type: ignore[arg-type]
                provider=prov,
                origin="demo",
                note=NOT_ONBOARDED,
            )
            for p, prov in (
                ("ml_forecast", "agentweather"),
                ("provider_forecast", "open_meteo"),
                ("observation", "openweather"),
                ("hazard", "agentweather"),
            )
        )
    issued = forecast_issued_at(c)
    ver = "rf-temperature_c-v3"
    if c.lifecycle == "temporarily_unavailable":
        ml = _cs(
            c,
            "ml_forecast",
            "agentweather",
            "stale",
            issued,
            "agentweather",
            version=ver,
            note="Serving the last cached forecast during a provider outage.",
        )
        obs = _cs(
            c,
            "observation",
            "openweather",
            "stale",
            DEMO_NOW - timedelta(minutes=42),
            "openweather",
            note="OpenWeather outage.",
        )
        hz = _cs(
            c,
            "hazard",
            "agentweather",
            "cached",
            issued,
            "agentweather",
            note="Hazards derived from the last cached forecast.",
        )
    elif c.city_id == "demo-dubai-ae":
        ml = CacheStatus(
            city_id=city_id,
            state="model_not_initialized",
            product="ml_forecast",
            provider="agentweather",
            origin="demo",
            note="AgentWeather models are not initialized; refresh never trains.",
        )
        obs = _cs(
            c, "observation", "openweather", "fresh", DEMO_NOW - timedelta(minutes=2), "openweather"
        )
        hz = CacheStatus(
            city_id=city_id,
            state="unavailable",
            product="hazard",
            provider="agentweather",
            origin="demo",
            note="Hazards require an AgentWeather forecast.",
        )
    elif c.city_id == "demo-sydney-au":
        ml = CacheStatus(
            city_id=city_id,
            state="expired",
            product="ml_forecast",
            provider="agentweather",
            origin="demo",
            note="No usable forecast: insufficient historical data.",
        )
        obs = _cs(
            c, "observation", "openweather", "fresh", DEMO_NOW - timedelta(minutes=2), "openweather"
        )
        hz = CacheStatus(
            city_id=city_id,
            state="unavailable",
            product="hazard",
            provider="agentweather",
            origin="demo",
            note="Hazards require an AgentWeather forecast.",
        )
    elif c.city_id == "demo-tokyo-jp":
        # On-demand city whose cached forecast outlived its TTL: a refresh is the next step.
        ml = _cs(
            c,
            "ml_forecast",
            "agentweather",
            "refresh_required",
            issued,
            "agentweather",
            version=ver,
            note="Cached forecast expired; refresh required.",
        )
        obs = _cs(
            c,
            "observation",
            "openweather",
            "cached",
            DEMO_NOW - timedelta(minutes=7),
            "openweather",
        )
        hz = _cs(c, "hazard", "agentweather", "refresh_required", issued, "agentweather")
    else:
        age = (DEMO_NOW - issued).total_seconds() if issued else 0
        state = "fresh" if age < 600 else "cached"
        ml = _cs(c, "ml_forecast", "agentweather", state, issued, "agentweather", version=ver)
        stale_obs = state == "cached"
        obs = _cs(
            c,
            "observation",
            "openweather",
            "cached" if stale_obs else "fresh",
            DEMO_NOW - timedelta(minutes=7 if stale_obs else 2),
            "openweather",
        )
        hz = _cs(c, "hazard", "agentweather", state, issued, "agentweather")
    pf = _cs(
        c, "provider_forecast", "open_meteo", "fresh", DEMO_NOW - timedelta(minutes=3), "open_meteo"
    )
    return (ml, pf, obs, hz)
