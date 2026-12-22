"""Weather and air-quality units, provenance and observation contracts."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentweather.schemas.cities import CityId
from agentweather.schemas.time import UtcTimestamp


class Output(StrEnum):
    AQI = "aqi"
    TEMPERATURE = "temperature_c"
    PRECIPITATION = "precipitation_mm"
    RAIN_PROBABILITY = "rain_probability_pct"
    HUMIDITY = "humidity_pct"
    UV = "uv_index"
    WIND_SPEED = "wind_speed_kmh"
    WIND_DIRECTION = "wind_direction_deg"


class AqiScale(StrEnum):
    US_EPA = "us_epa"
    OPENWEATHER_1_TO_5 = "openweather_1_to_5"
    AQICN_REPORTED = "aqicn_reported"


class SourceKind(StrEnum):
    STATION_MEASUREMENT = "station_measurement"
    MODEL_ESTIMATE = "model_estimate"
    HISTORICAL_OBSERVATION = "historical_observation"
    REANALYSIS = "reanalysis"
    EXTERNAL_FORECAST = "external_forecast"


class Provenance(BaseModel):
    provider: str = Field(min_length=1)
    source_kind: SourceKind
    source_ref: str = Field(min_length=1)
    available_at: UtcTimestamp


class WeatherValues(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    aqi: float | None = Field(default=None, ge=0)
    aqi_scale: AqiScale | None = None
    temperature_c: float | None = None
    precipitation_mm: float | None = Field(default=None, ge=0)
    humidity_pct: float | None = Field(default=None, ge=0, le=100)
    uv_index: float | None = Field(default=None, ge=0)
    wind_speed_kmh: float | None = Field(default=None, ge=0)
    wind_direction_deg: float | None = Field(default=None, ge=0, lt=360)

    @model_validator(mode="after")
    def check_aqi(self) -> Self:
        if (self.aqi is None) != (self.aqi_scale is None):
            raise ValueError("AQI and its scale must be provided together")
        if self.aqi_scale == AqiScale.OPENWEATHER_1_TO_5 and self.aqi not in (1, 2, 3, 4, 5):
            raise ValueError("OpenWeather AQI must be an integer from 1 to 5")
        return self


class Observation(WeatherValues):
    city_id: CityId
    observed_at: UtcTimestamp
    provenance: dict[Output, Provenance]
    quality_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_provenance(self) -> Self:
        present = {output for output in Output if getattr(self, output.value, None) is not None}
        if present != self.provenance.keys():
            raise ValueError("every observed value requires matching provenance")
        if any(p.source_kind == SourceKind.EXTERNAL_FORECAST for p in self.provenance.values()):
            raise ValueError("external forecasts cannot be stored as observations")
        return self
