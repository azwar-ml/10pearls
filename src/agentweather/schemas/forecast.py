"""Forecast origin, target, completeness and inference metadata."""

from datetime import datetime, timedelta
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, Field, model_validator

from agentweather.core.constants import FORECAST_HORIZON_HOURS
from agentweather.schemas.cities import CityId
from agentweather.schemas.time import UtcTimestamp
from agentweather.schemas.weather import Output, WeatherValues


def require_hour_boundary(value: datetime) -> datetime:
    if value.minute or value.second or value.microsecond:
        raise ValueError("forecast origin must be aligned to a UTC hour")
    return value


UtcHour = Annotated[UtcTimestamp, AfterValidator(require_hour_boundary)]


class ForecastPoint(WeatherValues):
    horizon_hours: int = Field(ge=1, le=FORECAST_HORIZON_HOURS)
    valid_at: UtcTimestamp
    rain_probability_pct: float | None = Field(default=None, ge=0, le=100)
    model_versions: dict[Output, str]

    @model_validator(mode="after")
    def check_versions(self) -> Self:
        present = {output for output in Output if getattr(self, output.value) is not None}
        if present != self.model_versions.keys() or any(
            not version.strip() for version in self.model_versions.values()
        ):
            raise ValueError("every available forecast value requires a model version")
        return self


class Forecast(BaseModel):
    city_id: CityId
    run_id: str = Field(min_length=1)
    issued_at: UtcTimestamp
    origin: UtcHour
    status: Literal["available", "partial", "unavailable"]
    points: list[ForecastPoint] = Field(default_factory=list)
    unavailable_reason: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_horizons(self) -> Self:
        if self.issued_at < self.origin:
            raise ValueError("forecast cannot be issued before its origin")
        if self.status == "unavailable":
            if self.points or not self.unavailable_reason:
                raise ValueError("unavailable forecasts require a reason and zero points")
            return self
        expected = list(range(1, FORECAST_HORIZON_HOURS + 1))
        if [point.horizon_hours for point in self.points] != expected:
            raise ValueError("expected horizons in order from +1h through +24h")
        if any(
            point.valid_at != self.origin + timedelta(hours=point.horizon_hours)
            for point in self.points
        ):
            raise ValueError("valid_at must equal origin plus the horizon")
        complete = all(len(point.model_versions) == len(Output) for point in self.points)
        any_values = any(point.model_versions for point in self.points)
        if self.status == "available":
            if not complete or self.unavailable_reason:
                raise ValueError("available forecasts require all outputs and no missing reason")
        elif complete or not any_values or not self.unavailable_reason:
            raise ValueError("partial forecasts require available values and a missing reason")
        return self
