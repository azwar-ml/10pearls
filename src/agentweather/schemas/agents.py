"""Audit contracts shared by the four planned agents."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from agentweather.schemas.cities import CityId
from agentweather.schemas.time import UtcTimestamp


class AgentName(StrEnum):
    FORECAST = "forecast"
    ALERT = "alert"
    WEATHER_REPORT = "weather_report"
    DRIFT = "drift"


class AgentDecision(BaseModel):
    city_id: CityId
    run_id: str = Field(min_length=1)
    agent: AgentName
    decided_at: UtcTimestamp
    rule_id: str = Field(min_length=1)
    input_refs: list[str]
    outcome: str = Field(min_length=1)
    status: Literal["completed", "skipped", "failed"]
