"""Dashboard data-service port, the unavailable (live-not-connected) service and factory.

Pages depend only on ``DashboardDataService``. The service is selected once per
process with ``AGENTWEATHER_DASHBOARD_MODE``:

* ``demo``: deterministic demonstration fixtures, labelled globally.
* ``live`` (default): the AgentWeather adapter with local reference evidence and telemetry.
  When the server listens on localhost only, it also reads current OpenWeather and AQICN
  data through the backend's private in-memory snapshot.

The services are read-only and never call Hopsworks or Groq. Pages do not call providers;
the backend snapshot fetches a city on first use and at most once every 30 minutes.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol, runtime_checkable

from dashboard.services.contracts import (
    AgentActivity,
    AirQualityReport,
    AlertView,
    CacheStatus,
    CitySearchResult,
    CitySummary,
    CurrentConditions,
    DataMode,
    DriftSummary,
    ExplanationBundle,
    ForecastBundle,
    HistoricalAnalytics,
    ModelPerformance,
    Output,
    RefreshResult,
    SystemHealth,
    WeatherReport,
    unavailable,
)

MODE_ENV = "AGENTWEATHER_DASHBOARD_MODE"
PUBLIC_DEMO_ENV = "AGENTWEATHER_PUBLIC_DEMO"
MAX_QUERY_LENGTH = 80


@runtime_checkable
class DashboardDataService(Protocol):
    """Read-only, city-scoped data access for every dashboard view."""

    @property
    def mode(self) -> DataMode: ...

    def now(self) -> datetime:
        """Reference instant for freshness and alert activity (UTC)."""
        ...

    def list_cities(self) -> list[CitySummary]: ...

    def search_cities(self, query: str, country_code: str | None = None) -> CitySearchResult: ...

    def get_city_metadata(self, city_id: str) -> CitySummary | None: ...

    def get_current_conditions(self, city_id: str) -> CurrentConditions: ...

    def get_forecast(self, city_id: str) -> ForecastBundle: ...

    def get_air_quality(self, city_id: str) -> AirQualityReport: ...

    def get_weather_report(self, city_id: str) -> WeatherReport: ...

    def get_alerts(self, city_id: str) -> list[AlertView]: ...

    def get_agent_activity(self, city_id: str | None = None) -> AgentActivity: ...

    def get_model_performance(self, city_id: str) -> ModelPerformance: ...

    def get_historical_analytics(
        self, city_id: str, start: datetime | None = None, end: datetime | None = None
    ) -> HistoricalAnalytics: ...

    def get_explanations(self, city_id: str, output: Output) -> ExplanationBundle: ...

    def get_drift_events(self, city_id: str) -> DriftSummary: ...

    def get_system_health(self) -> SystemHealth: ...

    def get_cache_status(self, city_id: str) -> list[CacheStatus]: ...

    def request_refresh(self, city_id: str) -> RefreshResult:
        """Explicit user refresh. Implementations must honour the backend cache policy:
        managed cities refresh on schedule; on-demand cities refresh only when the
        cached entry is expired or requires refresh. Never trains a model."""
        ...


LIVE_NOT_CONNECTED = "The live backend could not be initialized."


class UnavailableDashboardDataService:
    """Live mode without an integrated backend. Reports, never fabricates."""

    mode: DataMode = "unavailable"

    def __init__(self, reason: str = LIVE_NOT_CONNECTED) -> None:
        self._reason = reason

    def now(self) -> datetime:
        return datetime.now(UTC)

    def list_cities(self) -> list[CitySummary]:
        return []

    def search_cities(self, query: str, country_code: str | None = None) -> CitySearchResult:
        return CitySearchResult(query=query[:MAX_QUERY_LENGTH], candidates=[], message=self._reason)

    def get_city_metadata(self, city_id: str) -> CitySummary | None:
        return None

    def get_current_conditions(self, city_id: str) -> CurrentConditions:
        return CurrentConditions(
            city_id=city_id,
            availability=unavailable(self._reason),
            origin="unavailable",
            provider="none",
        )

    def get_forecast(self, city_id: str) -> ForecastBundle:
        return ForecastBundle(
            city_id=city_id,
            availability=unavailable(self._reason),
            origin="unavailable",
            provider="none",
        )

    def get_air_quality(self, city_id: str) -> AirQualityReport:
        return AirQualityReport(
            city_id=city_id,
            availability=unavailable(self._reason),
            origin="unavailable",
            provider="none",
        )

    def get_weather_report(self, city_id: str) -> WeatherReport:
        return WeatherReport(city_id=city_id, availability=unavailable(self._reason))

    def get_alerts(self, city_id: str) -> list[AlertView]:
        return []

    def get_agent_activity(self, city_id: str | None = None) -> AgentActivity:
        return AgentActivity(availability=unavailable(self._reason), origin="unavailable")

    def get_model_performance(self, city_id: str) -> ModelPerformance:
        return ModelPerformance(
            city_id=city_id, availability=unavailable(self._reason), origin="unavailable"
        )

    def get_historical_analytics(
        self, city_id: str, start: datetime | None = None, end: datetime | None = None
    ) -> HistoricalAnalytics:
        return HistoricalAnalytics(
            city_id=city_id, availability=unavailable(self._reason), origin="unavailable"
        )

    def get_explanations(self, city_id: str, output: Output) -> ExplanationBundle:
        return ExplanationBundle(
            city_id=city_id,
            output=output,
            availability=unavailable(self._reason),
            origin="unavailable",
        )

    def get_drift_events(self, city_id: str) -> DriftSummary:
        return DriftSummary(
            city_id=city_id, availability=unavailable(self._reason), origin="unavailable"
        )

    def get_system_health(self) -> SystemHealth:
        return SystemHealth(availability=unavailable(self._reason), origin="unavailable")

    def get_cache_status(self, city_id: str) -> list[CacheStatus]:
        return []

    def request_refresh(self, city_id: str) -> RefreshResult:
        return RefreshResult(
            city_id=city_id, accepted=False, state="unavailable", message=self._reason
        )


def resolve_mode(raw: str | None = None) -> DataMode:
    value = (raw if raw is not None else os.environ.get(MODE_ENV, "live")).strip().lower()
    if value in ("live", "demo"):
        return value
    return "unavailable"


def _local_only() -> bool:
    """True when the running server accepts connections from this computer only.

    Provider display rights cover private review, so any other address gets no provider data.
    """
    from streamlit import config

    return config.get_option("server.address") in ("127.0.0.1", "localhost", "::1")


def create_service(mode: DataMode | None = None) -> DashboardDataService:
    """Build the configured service. Live never silently falls back to demo data."""
    selected = mode or resolve_mode()
    if PUBLIC_DEMO_ENV in os.environ:
        if os.environ[PUBLIC_DEMO_ENV].strip().lower() != "true" or selected != "demo":
            return UnavailableDashboardDataService(
                "The public profile requires explicit demonstration mode."
            )
    if selected == "demo":
        from dashboard.services.demo_service import DemoDashboardDataService

        return DemoDashboardDataService()
    if selected == "live":
        from pydantic import ValidationError
        from pydantic_settings import SettingsError

        try:
            from agentweather.core.settings import Settings
            from agentweather.dashboard_adapter import LiveDashboardDataService

            settings = Settings()
            ports = {}
            if (
                settings.app_env != "production"
                and settings.private_openweather_snapshot_approved
                and settings.openweather_api_key.get_secret_value().strip()
                and _local_only()
            ):
                from agentweather.dashboard_sources import private_snapshots
                from agentweather.data.backfill import read_historical_policy
                from agentweather.monitoring.ledger import LocalLedger

                locations = read_historical_policy(Path("configs")).cities.values()
                ports["snapshot"] = private_snapshots(
                    settings,
                    {item.city_id: item.as_city() for item in locations},
                    ledger=LocalLedger(settings.dashboard_ledger_path),
                )
            return LiveDashboardDataService.from_settings(settings, **ports)
        except (ImportError, OSError, SettingsError, ValidationError):
            return UnavailableDashboardDataService()
    return UnavailableDashboardDataService()
