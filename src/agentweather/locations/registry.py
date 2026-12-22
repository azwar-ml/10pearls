"""Registry contract and process-local development implementation."""

from datetime import UTC, datetime
from threading import RLock
from typing import Protocol

from agentweather.schemas.cities import Location, OnboardingStatus, RegisteredCity


class CityRegistry(Protocol):
    """Persistence port for a future Hopsworks-backed implementation."""

    def register(self, location: Location) -> RegisteredCity: ...
    def get(self, city_id: str) -> RegisteredCity: ...
    def list_active(self) -> list[RegisteredCity]: ...
    def set_active(self, city_id: str, active: bool) -> RegisteredCity: ...
    def set_status(self, city_id: str, status: OnboardingStatus) -> RegisteredCity: ...


class LocalCityRegistry:
    """In-memory, isolated development registry. Persisted storage belongs behind CityRegistry."""

    def __init__(self, max_active: int):
        if max_active < 1:
            raise ValueError("at least one active city must be allowed")
        self.max_active = max_active
        self._rows: dict[str, RegisteredCity] = {}
        self._lock = RLock()

    def register(self, location: Location) -> RegisteredCity:
        with self._lock:
            if location.city_id not in self._rows:
                now = datetime.now(UTC)
                self._rows[location.city_id] = RegisteredCity(
                    **location.model_dump(),
                    created_at=now,
                    updated_at=now,
                )
            return self.get(location.city_id)

    def get(self, city_id: str) -> RegisteredCity:
        with self._lock:
            return self._rows[city_id]

    def list_active(self) -> list[RegisteredCity]:
        with self._lock:
            return [city for city in self._rows.values() if city.active]

    def set_active(self, city_id: str, active: bool) -> RegisteredCity:
        with self._lock:
            city = self.get(city_id)
            if city.active == active:
                return city
            if active and len(self.list_active()) >= self.max_active:
                raise ValueError("active city limit reached")
            city = city.model_copy(update={"active": active, "updated_at": datetime.now(UTC)})
            self._rows[city_id] = city
            return city

    def set_status(self, city_id: str, status: OnboardingStatus) -> RegisteredCity:
        with self._lock:
            status = OnboardingStatus(status)
            if status == OnboardingStatus.READY:
                raise ValueError(
                    "ready requires verified data and model artifacts in a later phase"
                )
            city = self.get(city_id).model_copy(
                update={"onboarding_status": status, "updated_at": datetime.now(UTC)},
            )
            self._rows[city_id] = city
            return city
