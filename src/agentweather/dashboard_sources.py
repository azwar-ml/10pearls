"""Permissioned composition for one supervised, ephemeral live weather review."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

import httpx

from agentweather.agents.contracts import Request, Response, SourceTerms
from agentweather.agents.policy import load_risk_policy
from agentweather.agents.workflow import Source, WeatherWorkflow
from agentweather.core.exceptions import MissingCredentialsError
from agentweather.core.http import ErrorCategory, JsonTransport, ProviderError
from agentweather.core.settings import Settings
from agentweather.data.sources.aqicn import AQICN
from agentweather.data.sources.openweather import OpenWeather
from agentweather.llm.groq import GroqGenerator
from agentweather.locations.persistent_registry import _city
from agentweather.monitoring.ledger import LocalLedger
from agentweather.schemas.cities import City, RegisteredCity, is_synthetic_city
from agentweather.storage.feature_store import Store
from agentweather.storage.phase02_schema import CITIES_V2

SNAPSHOT_TTL_SECONDS = 1800
SNAPSHOT_RETRY_SECONDS = 300
OPENWEATHER_TERMS = SourceTerms(
    provider="openweather",
    license_url="https://openweathermap.org/faq",
    attribution="OpenWeather",
)
AQICN_TERMS = SourceTerms(
    provider="aqicn",
    license_url="https://aqicn.org/api/tos/",
    attribution="World Air Quality Index Project",
)


def read_registered_cities(store: Store) -> list[RegisteredCity]:
    """Read only the previously approved v2 registry through an injected store."""
    return [
        _city(row)
        for row in store.registry_rows(CITIES_V2)
        if not is_synthetic_city(row["city_id"])
    ]


def _with_credentials(settings, provider, fetch):
    def call(city):
        try:
            settings.require_credentials(provider)
        except MissingCredentialsError:
            raise ProviderError(ErrorCategory.AUTHENTICATION) from None
        return fetch(city)

    return call


def private_weather_review(
    settings: Settings,
    city: City,
    *,
    openweather_grant: SourceTerms | None = None,
    aqicn_grant: SourceTerms | None = None,
    groq_free_granted: bool = False,
    ledger: LocalLedger | None = None,
    config: Path = Path("configs"),
) -> Response:
    """No snapshot storage. The caller is responsible for permissions and access control."""
    if settings.app_env == "production" or is_synthetic_city(city.city_id):
        raise ValueError("supervised provider review is private only")
    if openweather_grant and openweather_grant.provider != "openweather":
        raise ValueError("invalid weather source grant")
    if aqicn_grant and aqicn_grant.provider != "aqicn":
        raise ValueError("invalid station source grant")
    with httpx.Client() as client:
        transport = JsonTransport(
            client,
            timeout=min(settings.provider_timeout_seconds, 5),
            attempts=2,
            max_wait=2,
        )
        sources = []
        if openweather_grant:
            weather = OpenWeather(transport, settings.openweather_api_key.get_secret_value())
            sources.extend(
                Source(openweather_grant, _with_credentials(settings, "openweather", fetch))
                for fetch in (
                    lambda item: [weather.current_weather(item)],
                    weather.forecast,
                    weather.pollution,
                )
            )
        if aqicn_grant:
            aqicn = AQICN(
                transport,
                settings.aqicn_api_token.get_secret_value(),
                max_distance_km=settings.aqicn_max_distance_km,
                max_age=timedelta(hours=settings.aqicn_max_age_hours),
            )
            sources.append(
                Source(
                    aqicn_grant,
                    _with_credentials(
                        settings,
                        "aqicn",
                        lambda item: [
                            aqicn.coordinate_feed(item, as_of=datetime.now(UTC)),
                        ],
                    ),
                )
            )
        generator = (
            GroqGenerator(settings, transport, max_requests=1) if groq_free_granted else None
        )
        workflow = WeatherWorkflow(
            resolve_city=lambda key: city if key == city.city_id else None,
            policy=load_risk_policy(config),
            sources=tuple(sources),
            wording=(
                lambda system, prompt: generator.generate_with_metadata(
                    instructions=system,
                    input_text=prompt,
                )
            )
            if generator
            else None,
            telemetry=ledger.append if ledger else None,
        )
        return workflow.invoke(
            Request(
                request_id=uuid4().hex,
                city_id=city.city_id,
                requested_at=datetime.now(UTC),
            )
        )


def private_snapshots(
    settings: Settings,
    cities: dict[str, City],
    *,
    ledger: LocalLedger | None = None,
    review: Callable[..., Response] = private_weather_review,
    clock: Callable[[], float] = monotonic,
    utc_now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Callable[[str], Response | None]:
    """In-memory OpenWeather snapshot port for one approved local reviewer.

    Refresh on demand after the TTL or an earlier observation expiry, with a
    retry floor. The adapter still filters individual expired values. AQICN
    responses are excluded. Only execution metadata can reach disk.
    """
    if not settings.private_openweather_snapshot_approved or settings.app_env == "production":
        return lambda _city_id: None
    cities = dict(list(cities.items())[: settings.max_active_cities])
    locks = {city_id: Lock() for city_id in cities}
    held: dict[str, tuple[float, Response | None]] = {}

    def read(city_id: str) -> Response | None:
        if city_id not in locks:
            return None
        with locks[city_id]:
            if city_id in held and clock() < held[city_id][0]:
                return held[city_id][1]
            try:
                response = review(
                    settings,
                    cities[city_id],
                    openweather_grant=OPENWEATHER_TERMS,
                    ledger=ledger,
                )
            except (OSError, ValueError, RuntimeError, httpx.HTTPError):
                response = None
            received_at = utc_now()
            remaining = [
                (item.usable_until - received_at).total_seconds()
                for item in (response.observations if response is not None else ())
                if item.usable_until > received_at
            ]
            wait = max(
                SNAPSHOT_RETRY_SECONDS,
                min(SNAPSHOT_TTL_SECONDS, min(remaining, default=0)),
            )
            held[city_id] = (clock() + wait, response)
            return response

    return read
