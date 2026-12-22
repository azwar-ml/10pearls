"""Small, opt-in connectivity checks with sanitized structured evidence."""

import json
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from dotenv import dotenv_values

from agentweather.core.exceptions import MissingCredentialsError
from agentweather.core.http import ErrorCategory, JsonTransport, ProviderError
from agentweather.core.settings import Settings
from agentweather.data.sources.aqicn import AQICN, StationUnavailable
from agentweather.data.sources.open_meteo import OpenMeteo
from agentweather.data.sources.openweather import OpenWeather
from agentweather.llm.groq import GroqGenerator
from agentweather.locations.geocoding import Geocoder
from agentweather.schemas.cities import City
from agentweather.schemas.weather import Output

PROVIDERS = ("openweather", "geocoding", "aqicn", "groq", "hopsworks", "open_meteo")
GEOCODING_CITIES = (
    ("Lahore", "PK", "Asia/Karachi"),
    ("London", "GB", "Europe/London"),
    ("New York", "US", "America/New_York"),
    ("Dubai", "AE", "Asia/Dubai"),
    ("Tokyo", "JP", "Asia/Tokyo"),
    ("Toronto", "CA", "America/Toronto"),
    ("Sydney", "AU", "Australia/Sydney"),
)
_CREDENTIALS = (
    "openweather_api_key",
    "aqicn_api_token",
    "groq_api_key",
    "hopsworks_api_key",
    "hopsworks_host",
    "hopsworks_project",
)
_LIMITS = {
    "openweather": "Subscription-dependent weather history and One Call are excluded.",
    "geocoding": "Results reflect provider ranking, with at most five candidates per query.",
    "aqicn": "Station data is checked in memory and subject to retention and attribution terms.",
    "groq": "One structured generation on the configured eligible model; plan billing is external.",
    "hopsworks": "Read-only metadata checks; server compatibility uses SDK major/minor policy.",
    "open_meteo": "One UTC day per endpoint. Reanalysis and archived forecasts are modeled data.",
}


@dataclass
class ProbeResult:
    provider: str
    capability: str
    status: str
    timestamp: str
    latency_ms: float | None
    error_category: str | None
    evidence: dict
    limitations: str


def local_settings(env_file: Path = Path(".env")) -> Settings:
    config = dotenv_values(env_file, interpolate=False)
    return Settings(
        _env_file=env_file, **{key: config.get(key.upper(), "") or "" for key in _CREDENTIALS}
    )


def _checked(
    provider: str, capability: str, query: Callable | None, category: str | None = None
) -> ProbeResult:
    stamp = datetime.now(UTC).isoformat()
    started = time.monotonic()
    evidence = {}
    if query is None:
        status, elapsed = "skipped", None
    else:
        try:
            evidence = query()
            category = evidence.pop("error", None)
        except StationUnavailable as exc:
            category = exc.category
            evidence = exc.evidence
        except ProviderError as exc:
            category = exc.category
        except Exception:
            category = "unexpected_error"
        elapsed = round((time.monotonic() - started) * 1000, 2)
        status = "failed" if category else "verified"
    return ProbeResult(
        provider, capability, status, stamp, elapsed, category, evidence, _LIMITS[provider]
    )


def _records(items) -> dict:
    if not items:
        raise ProviderError(ErrorCategory.UNAVAILABLE)
    return {
        "sample_count": len(items),
        "fields": [
            output.value
            for output in Output
            if any(getattr(item, output.value, None) is not None for item in items)
        ],
        "source_kinds": sorted({item.source_kind for item in items}),
        "first_valid_utc": min(item.valid_at for item in items).isoformat(),
        "last_valid_utc": max(item.valid_at for item in items).isoformat(),
    }


def _city_match(geocoder, name, country, zone):
    rows = geocoder.search(name, country)
    match = next(
        (
            row
            for row in rows
            if row.timezone == zone
            and name.casefold() in {row.city_name.casefold(), (row.english_name or "").casefold()}
        ),
        None,
    )
    if match is None:
        return {
            "error": "no_matching_city",
            "candidate_count": len(rows),
            "expected_timezone": zone,
        }
    return {"candidate_count": len(rows), "timezone": match.timezone, "city_id": match.city_id}


def _ambiguous(geocoder):
    rows = geocoder.search("London")
    return {
        "candidate_count": len(rows),
        "distinct_candidates": len({row.city_id for row in rows}),
        "error": None if len(rows) >= 2 else "provider_returned_fewer_than_two",
    }


def _reverse(geocoder, city):
    rows = geocoder.reverse(city.latitude, city.longitude)
    return {"candidate_count": len(rows), "error": None if rows else "unavailable"}


def _hopsworks(settings):
    if not re.fullmatch(r"[a-zA-Z0-9.-]+", settings.hopsworks_host) or not re.fullmatch(
        r"[a-zA-Z0-9_-]+",
        settings.hopsworks_project,
    ):
        return {"error": "invalid_configuration"}
    try:
        result = subprocess.run(
            [sys.executable, "-m", "agentweather.storage.connectivity"],
            capture_output=True,
            text=True,
            check=False,
            timeout=35,
        )
        if result.returncode:
            return {"error": "sdk_error"}
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    except (OSError, ValueError):
        return {"error": "sdk_error"}


def _groq(settings, http):
    generation = GroqGenerator(settings, http).generate_with_metadata(
        instructions='Return a JSON object with text set to "ok".',
        input_text="Connectivity check.",
    )
    category = generation.status
    if category == "ok":
        category = None if generation.text.strip().lower() == "ok" else "invalid_response"
    return {
        "error": category,
        "model": settings.groq_model if category is None else None,
        "usage": generation.usage.model_dump() if generation.usage else None,
    }


def run_probes(settings: Settings, providers=PROVIDERS) -> list[ProbeResult]:
    city = City(
        city_id="probe-city",
        name=settings.default_city_name,
        country_code=settings.default_city_country,
        latitude=settings.default_city_latitude,
        longitude=settings.default_city_longitude,
        timezone=settings.default_city_timezone,
    )
    now = datetime.now(UTC)
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    with httpx.Client(
        limits=httpx.Limits(max_connections=2, max_keepalive_connections=2)
    ) as client:
        http = JsonTransport(client, timeout=settings.provider_timeout_seconds, attempts=1)
        geocoder = Geocoder(http, settings.openweather_api_key.get_secret_value())
        weather = OpenWeather(http, settings.openweather_api_key.get_secret_value())
        aqicn = AQICN(
            http,
            settings.aqicn_api_token.get_secret_value(),
            max_distance_km=settings.aqicn_max_distance_km,
            max_age=timedelta(hours=settings.aqicn_max_age_hours),
        )
        meteo = OpenMeteo(http)
        plans = {
            "openweather": {
                "current_weather": lambda: _records([weather.current_weather(city)]),
                "forecast": lambda: _records(weather.forecast(city)),
                "current_pollution": lambda: _records(weather.pollution(city)),
                "pollution_history": lambda: _records(
                    weather.pollution_history(
                        city,
                        start=now - timedelta(days=1, hours=3),
                        end=now - timedelta(days=1),
                    )
                ),
            },
            "geocoding": {
                **{
                    f"{name}, {country}": lambda n=name, c=country, z=zone: _city_match(
                        geocoder,
                        n,
                        c,
                        z,
                    )
                    for name, country, zone in GEOCODING_CITIES
                },
                "ambiguous_london": lambda: _ambiguous(geocoder),
                "reverse_default_city": lambda: _reverse(geocoder, city),
            },
            "aqicn": {
                "coordinate_feed": lambda: _records(
                    [aqicn.coordinate_feed(city, as_of=datetime.now(UTC))]
                ),
                "city_feed": lambda: _records([aqicn.city_feed(city, as_of=datetime.now(UTC))]),
            },
            "groq": {"structured_completion": lambda: _groq(settings, http)},
            "hopsworks": {"sdk_metadata": lambda: _hopsworks(settings)},
            "open_meteo": {
                "weather_archive": lambda: _records(
                    meteo.weather_history(
                        city,
                        start=day - timedelta(days=14),
                        end=day - timedelta(days=13),
                    )
                ),
                "air_archive": lambda: _records(
                    meteo.air_archive(
                        city,
                        start=day - timedelta(days=2),
                        end=day - timedelta(days=1),
                    )
                ),
            },
        }
        results = []
        for provider in dict.fromkeys(providers):
            blocked = None
            try:
                if provider != "open_meteo":
                    settings.require_credentials(
                        "openweather" if provider == "geocoding" else provider
                    )
            except MissingCredentialsError:
                blocked = "missing_credentials"
            if provider == "groq" and not settings.llm_enabled and blocked is None:
                blocked = "disabled"
            for capability, operation in plans[provider].items():
                result = _checked(
                    provider, capability, operation if blocked is None else None, blocked
                )
                results.append(result)
                if result.error_category in {
                    ErrorCategory.AUTHENTICATION,
                    ErrorCategory.RATE_LIMIT,
                }:
                    blocked = result.error_category
        return results


def save_report(results: list[ProbeResult], directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = directory / f"connectivity-{stamp}.json"
    with path.open("x", encoding="utf-8") as output:
        json.dump([asdict(result) for result in results], output, indent=2, ensure_ascii=False)
        output.write("\n")
    return path
