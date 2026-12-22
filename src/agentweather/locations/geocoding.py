"""OpenWeather geocoding with offline IANA timezone resolution."""

from collections import deque
from collections.abc import Callable
from functools import cached_property
from hashlib import sha256
from threading import Lock
from time import monotonic
from unicodedata import category, normalize

from pydantic import BaseModel, Field

from agentweather.core.http import ErrorCategory, JsonTransport, ProviderError, invalid_response
from agentweather.schemas.cities import Coordinates, Location


def city_id_for(country: str, latitude: float, longitude: float) -> str:
    identity = f"{country}:{round(latitude * 10000)}:{round(longitude * 10000)}"
    return f"ow-{sha256(identity.encode()).hexdigest()[:24]}"


class Geocoder:
    def __init__(
        self,
        http: JsonTransport,
        key: str,
        timezone_at: Callable[..., str | None] | None = None,
        *,
        searches_per_minute: int = 12,
        simultaneous_searches: int = 2,
    ):
        if min(searches_per_minute, simultaneous_searches) < 1:
            raise ValueError("search limits must be positive")
        self.http = http
        self.key = key
        self.lookup_timezone = timezone_at
        self.searches_per_minute = searches_per_minute
        self.simultaneous_searches = simultaneous_searches
        self._search_lock = Lock()
        self._calls: deque[float] = deque()
        self._pending: set[tuple] = set()

    @cached_property
    def timezone_at(self) -> Callable[..., str | None]:
        if self.lookup_timezone is not None:
            return self.lookup_timezone
        from timezonefinder import TimezoneFinder

        return TimezoneFinder().timezone_at

    def search(self, name: str, country: str | None = None, limit: int = 5) -> list[Location]:
        if len(name) > 120 or any(category(char).startswith("C") for char in name):
            raise ValueError("invalid city search text")
        name = " ".join(normalize("NFKC", name).split())
        country = country.strip().upper() if country is not None else None
        if (
            not 1 <= len(name) <= 80
            or "," in name
            or not any(char.isalpha() for char in name)
            or country is not None
            and (len(country) != 2 or not country.isascii() or not country.isalpha())
        ):
            raise ValueError("expected a city name and optional ISO country code")
        if not 1 <= limit <= 5:
            raise ValueError("geocoding supports 1 to 5 results")
        query = f"{name},{country}" if country else name
        identity = (name.casefold(), country)
        with self._search_lock:
            now = monotonic()
            while self._calls and self._calls[0] <= now - 60:
                self._calls.popleft()
            if (
                identity in self._pending
                or len(self._pending) >= self.simultaneous_searches
                or len(self._calls) >= self.searches_per_minute
            ):
                raise ProviderError(ErrorCategory.BUDGET)
            self._calls.append(now)
            self._pending.add(identity)
        try:
            return self._get("direct", {"q": query}, country, limit)
        finally:
            with self._search_lock:
                self._pending.remove(identity)

    def reverse(self, latitude: float, longitude: float, limit: int = 5) -> list[Location]:
        point = Coordinates(latitude=latitude, longitude=longitude)
        params = {"lat": point.latitude, "lon": point.longitude}
        return self._get("reverse", params, None, limit)

    def _get(self, operation: str, params: dict, country: str | None, limit: int):
        if not 1 <= limit <= 5:
            raise ValueError("geocoding supports 1 to 5 results")
        payload = self.http.request(
            "GET",
            f"https://api.openweathermap.org/geo/1.0/{operation}",
            endpoint=f"openweather.geo.{operation}",
            params={**params, "limit": limit, "appid": self.key},
        )
        if not isinstance(payload, list):
            raise invalid_response()
        candidates = {}
        for entry in payload:
            try:
                row = _GeoRow.model_validate(entry)
                if country and row.country != country:
                    continue
                point = Coordinates(latitude=row.lat, longitude=row.lon)
                timezone = self.timezone_at(lat=point.latitude, lng=point.longitude)
                if not timezone or timezone.startswith("Etc/GMT"):
                    continue
                # Exclude display name and region so aliases resolve to the same location.
                city_id = city_id_for(row.country, row.lat, row.lon)
                candidates[city_id] = Location(
                    city_id=city_id,
                    city_name=row.name,
                    english_name=row.local_names.get("en"),
                    country_code=row.country,
                    region=row.state,
                    latitude=row.lat,
                    longitude=row.lon,
                    timezone=timezone,
                )
            except (TypeError, ValueError):
                raise invalid_response() from None
        return list(candidates.values())


class _GeoRow(BaseModel):
    name: str
    country: str
    lat: float
    lon: float
    state: str | None = None
    local_names: dict[str, str] = Field(default_factory=dict)
