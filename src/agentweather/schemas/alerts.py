"""Alert inputs and persisted alert contract."""

from typing import Literal

from pydantic import BaseModel, Field

from agentweather.schemas.cities import CityId
from agentweather.schemas.time import UtcTimestamp

Audience = Literal["general_public", "sensitive_groups", "outdoor_workers"]
Severity = Literal["advisory", "high", "severe"]


class WeatherAlert(BaseModel):
    city_id: CityId
    alert_id: str = Field(min_length=1)
    rule_id: str = Field(min_length=1)
    forecast_run_id: str = Field(min_length=1)
    valid_at: UtcTimestamp
    severity: Severity
    audience: Audience
    message: str = Field(min_length=1)
