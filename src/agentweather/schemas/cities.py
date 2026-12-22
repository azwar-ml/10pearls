"""City identity and registry contracts."""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from agentweather.core.settings import validate_timezone
from agentweather.schemas.time import UtcTimestamp

CityId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")]


SYNTHETIC_CITY_PREFIX = "phase02b-synthetic-"
CACHE_FIXTURE_PREFIX = "phase02c-synthetic-"


def is_synthetic_city(city_id: str) -> bool:
    return city_id.startswith((SYNTHETIC_CITY_PREFIX, CACHE_FIXTURE_PREFIX))


class CityStatus(StrEnum):
    PENDING = "pending"
    ACTIVE = "active"
    INSUFFICIENT_DATA = "insufficient_data"
    INACTIVE = "inactive"


class Coordinates(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class City(Coordinates):
    city_id: CityId
    name: str = Field(min_length=1)
    country_code: str = Field(pattern=r"^[A-Z]{2}$")
    timezone: str
    status: CityStatus = CityStatus.PENDING

    @field_validator("timezone")
    @classmethod
    def check_timezone(cls, value: str) -> str:
        return validate_timezone(value)


class Location(Coordinates):
    model_config = ConfigDict(frozen=True)

    city_id: CityId
    city_name: str = Field(min_length=1)
    english_name: str | None = None
    country_code: str = Field(pattern=r"^[A-Z]{2}$")
    region: str | None = None
    timezone: str

    @field_validator("timezone")
    @classmethod
    def check_timezone(cls, value: str) -> str:
        return validate_timezone(value)

    def as_city(self) -> City:
        return City(
            city_id=self.city_id,
            name=self.city_name,
            country_code=self.country_code,
            latitude=self.latitude,
            longitude=self.longitude,
            timezone=self.timezone,
        )


class OnboardingStatus(StrEnum):
    PENDING = "pending"
    VALIDATING_SOURCES = "validating_sources"
    AWAITING_BACKFILL = "awaiting_backfill"
    AWAITING_TRAINING = "awaiting_training"
    READY = "ready"
    INSUFFICIENT_DATA = "insufficient_data"
    FAILED = "failed"


class CityMode(StrEnum):
    MANAGED = "managed"
    ON_DEMAND = "on_demand"


class RegisteredCity(Location):
    active: bool = False
    onboarding_status: OnboardingStatus = OnboardingStatus.PENDING
    created_at: UtcTimestamp
    updated_at: UtcTimestamp
    mode: CityMode = CityMode.MANAGED
    source_capabilities: dict[str, Literal["available", "unavailable", "disabled"]] = Field(
        default_factory=dict
    )
