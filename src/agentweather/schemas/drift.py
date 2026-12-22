"""Drift observation and persisted trigger contract."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agentweather.schemas.cities import CityId
from agentweather.schemas.time import UtcTimestamp


class DriftCheck(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    city_id: CityId
    run_id: str = Field(min_length=1)
    checked_at: UtcTimestamp
    kind: Literal["feature", "performance"]
    metric_key: str = Field(min_length=1)
    sample_count: int = Field(ge=0)
    score: float | None = None
    threshold: float = Field(ge=0)
    status: Literal["stable", "drift", "insufficient_data"]
    retraining_request_id: str | None = None
