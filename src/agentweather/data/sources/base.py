"""Source adapter boundary for live and historical ingestion."""

from datetime import datetime
from typing import Protocol

from agentweather.schemas.cities import City
from agentweather.schemas.weather import Observation


class ObservationSource(Protocol):
    def fetch_live(self, city: City, *, as_of: datetime) -> list[Observation]:
        """Fetch current observations whose effective source time is at or before the cutoff."""
        ...

    def fetch_history(self, city: City, *, start: datetime, end: datetime) -> list[Observation]:
        """Return observations in the UTC interval [start, end)."""
        ...
