"""Persistent registry using the Phase 02 Feature Store port."""

import json
from datetime import UTC, datetime

from agentweather.data.quality import epoch, instant
from agentweather.schemas.cities import (
    CityMode,
    Location,
    OnboardingStatus,
    RegisteredCity,
    is_synthetic_city,
)
from agentweather.storage.feature_store import Store
from agentweather.storage.phase02_schema import CITIES, CITIES_V2


class PersistentCityRegistry:
    """Registry writes are serialized by the supervised CLI single-writer lock."""

    def __init__(self, store: Store, max_active: int, *, registry_version: int = 1):
        if max_active < 1:
            raise ValueError("at least one active city must be allowed")
        self.store = store
        self.max_active = max_active
        if registry_version not in (1, 2):
            raise ValueError("unsupported city registry version")
        self.table = CITIES_V2 if registry_version == 2 else CITIES

    def register(self, location: Location) -> RegisteredCity:
        if is_synthetic_city(location.city_id):
            raise ValueError("reserved fixture identity")
        try:
            return self.get(location.city_id)
        except KeyError:
            now = datetime.now(UTC)
            mode = CityMode.ON_DEMAND if self.table.version == 2 else CityMode.MANAGED
            city = RegisteredCity(
                **location.model_dump(),
                created_at=now,
                updated_at=now,
                mode=mode,
            )
            return self._save(city)

    def get(self, city_id: str) -> RegisteredCity:
        rows = self.store.read(self.table, city_id)
        if not rows:
            raise KeyError(city_id)
        if len(rows) != 1:
            raise ValueError("duplicate registry city identity")
        return _city(rows[0])

    def list_active(self) -> list[RegisteredCity]:
        rows = self.store.active_cities(self.table)
        managed = sum(row.get("mode", CityMode.MANAGED) == CityMode.MANAGED for row in rows)
        if managed > self.max_active or len({row["city_id"] for row in rows}) != len(rows):
            raise ValueError("registry active city limit or identity violation")
        return [_city(row) for row in sorted(rows, key=lambda row: row["city_id"])]

    def set_active(self, city_id: str, active: bool) -> RegisteredCity:
        city = self.get(city_id)
        if city.active == active:
            return city
        if active and city.mode == CityMode.MANAGED and self._managed_at_capacity():
            raise ValueError("active city limit reached")
        return self._save(
            city.model_copy(update={"active": active, "updated_at": datetime.now(UTC)})
        )

    def set_mode(self, city_id: str, mode: CityMode) -> RegisteredCity:
        city = self.get(city_id)
        mode = CityMode(mode)
        if mode == city.mode:
            return city
        if self.table.version != 2:
            raise ValueError("mode changes require city_registry v2")
        if city.active and mode == CityMode.MANAGED and self._managed_at_capacity():
            raise ValueError("active city limit reached")
        return self._save(city.model_copy(update={"mode": mode, "updated_at": datetime.now(UTC)}))

    def _managed_at_capacity(self) -> bool:
        return sum(city.mode == CityMode.MANAGED for city in self.list_active()) >= self.max_active

    def set_status(self, city_id: str, status: OnboardingStatus) -> RegisteredCity:
        status = OnboardingStatus(status)
        if status == OnboardingStatus.READY:
            raise ValueError("ready requires evidence from later phases")
        return self._save(
            self.get(city_id).model_copy(
                update={"onboarding_status": status, "updated_at": datetime.now(UTC)},
            )
        )

    def set_source_capabilities(self, city_id: str, capabilities: dict[str, str]) -> RegisteredCity:
        city = self.get(city_id)
        checked = RegisteredCity.model_validate(
            city.model_dump()
            | {"source_capabilities": capabilities, "updated_at": datetime.now(UTC)}
        )
        return self._save(checked)

    def _save(self, city: RegisteredCity) -> RegisteredCity:
        row = city.model_dump(mode="json")
        row["created_at"], row["updated_at"] = epoch(city.created_at), epoch(city.updated_at)
        row["source_capabilities"] = json.dumps(city.source_capabilities, sort_keys=True)
        if self.table.version == 1:
            row.pop("mode")
        self.store.upsert(self.table, [row])
        return _city(row)


def migrate_registry(store: Store, initial_managed_id: str, *, apply: bool = False) -> dict:
    """Copy v1 metadata into missing v2 keys. Run under the supervised writer lock."""
    source = store.registry_rows(CITIES)
    target = store.registry_rows(CITIES_V2)
    source_cities = {row["city_id"]: _city(row) for row in source}
    target_cities = {row["city_id"]: _city(row) for row in target}
    if (
        len(source_cities) != len(source)
        or len(target_cities) != len(target)
        or initial_managed_id not in source_cities
        or any(is_synthetic_city(key) for key in source_cities.keys() | target_cities.keys())
    ):
        raise ValueError("invalid registry migration inventory")
    for city_id in source_cities.keys() & target_cities.keys():
        old, new = source_cities[city_id], target_cities[city_id]
        if (old.country_code, old.latitude, old.longitude, old.created_at) != (
            new.country_code,
            new.latitude,
            new.longitude,
            new.created_at,
        ):
            raise ValueError("conflicting existing registry identity")
    planned = [
        row
        | {
            "mode": str(
                CityMode.MANAGED if row["city_id"] == initial_managed_id else CityMode.ON_DEMAND
            )
        }
        for row in source
        if row["city_id"] not in target_cities
    ]
    for row in planned:
        _city(row)
    inserted = store.upsert(CITIES_V2, planned) if apply and planned else 0
    return {
        "source": len(source),
        "existing": len(target),
        "missing": len(planned),
        "inserted": inserted,
    }


def _city(row: dict) -> RegisteredCity:
    return RegisteredCity.model_validate(
        row
        | {
            "source_capabilities": json.loads(row["source_capabilities"]),
            "created_at": instant(row["created_at"]),
            "updated_at": instant(row["updated_at"]),
        }
    )
