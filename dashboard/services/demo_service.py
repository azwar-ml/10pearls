"""Demonstration implementation of ``DashboardDataService``.

Serves deterministic synthetic fixtures from ``dashboard.fixtures.demo_data``. Every
bundle is labelled ``origin="demo"`` (the Dubai provider fallback is labelled
``provider_forecast`` and names Open-Meteo). Nothing here performs I/O, calls a provider,
or reads credentials; ``request_refresh`` is simulated.
"""

from __future__ import annotations

from datetime import datetime

from dashboard.fixtures import demo_data as dd
from dashboard.services.contracts import (
    AgentActivity,
    AirQualityReport,
    AlertView,
    Availability,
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
)

MAX_QUERY_LENGTH = 80
MAX_RESULTS = 5


class DemoDashboardDataService:
    """Read-only, deterministic demonstration data. Never presented as live."""

    mode: DataMode = "demo"

    # ------------------------------------------------------------------ cities

    def now(self) -> datetime:
        return dd.DEMO_NOW

    def list_cities(self) -> list[CitySummary]:
        return [dd.to_summary(c) for c in dd.registered_cities()]

    def search_cities(self, query: str, country_code: str | None = None) -> CitySearchResult:
        q = (query or "").strip()[:MAX_QUERY_LENGTH]
        if not q:
            return CitySearchResult(query="", candidates=[], message="Enter a city name to search.")
        needle = q.casefold()
        cc = country_code.strip().upper() if country_code and country_code.strip() else None
        prefix: list[dd.CityDef] = []
        inner: list[dd.CityDef] = []
        for c in dd.catalogue():
            if cc and c.country_code != cc:
                continue
            name = c.name.casefold()
            if name.startswith(needle):
                prefix.append(c)
            elif needle in name:
                inner.append(c)
        hits = (prefix + inner)[:MAX_RESULTS]
        return CitySearchResult(
            query=q,
            candidates=[dd.to_summary(c) for c in hits],
            registered_ids=[c.city_id for c in hits if c.registered],
            message=None if hits else "No matching cities found.",
        )

    def get_city_metadata(self, city_id: str) -> CitySummary | None:
        c = dd.get_city(city_id)
        return None if c is None else dd.to_summary(c)

    # ------------------------------------------------------------------ gating

    @staticmethod
    def _gate(city_id: str) -> Availability | None:
        """Availability to return when no data can exist, else ``None``."""
        c = dd.get_city(city_id)
        if c is None:
            return dd.unknown()
        if not c.registered:
            return dd.not_onboarded()
        return None

    @staticmethod
    def _no_models(city_id: str) -> Availability | None:
        gate = DemoDashboardDataService._gate(city_id)
        if gate is not None:
            return gate
        c = dd.get_city(city_id)
        assert c is not None
        if c.has_models:
            return None
        if c.lifecycle == "insufficient_data":
            return Availability(
                state="not_initialized",
                reason="No AgentWeather models: insufficient historical data to train.",
            )
        return Availability(
            state="not_initialized",
            reason="AgentWeather models are not initialized for this city; refresh never "
            "trains a model.",
        )

    # ------------------------------------------------------------------ weather

    def get_current_conditions(self, city_id: str) -> CurrentConditions:
        gate = self._gate(city_id)
        if gate is not None:
            return CurrentConditions(
                city_id=city_id, availability=gate, origin="demo", provider="OpenWeather"
            )
        return dd.build_current(city_id)

    def get_forecast(self, city_id: str) -> ForecastBundle:
        gate = self._gate(city_id)
        if gate is not None:
            return ForecastBundle(
                city_id=city_id, availability=gate, origin="demo", provider="agentweather (demo)"
            )
        return dd.build_forecast(city_id)

    def get_air_quality(self, city_id: str) -> AirQualityReport:
        gate = self._gate(city_id)
        if gate is not None:
            return AirQualityReport(
                city_id=city_id, availability=gate, origin="demo", provider="none"
            )
        return dd.build_air_quality(city_id)

    def get_weather_report(self, city_id: str) -> WeatherReport:
        gate = self._gate(city_id)
        if gate is not None:
            return WeatherReport(city_id=city_id, availability=gate)
        return dd.build_report(city_id)

    def get_alerts(self, city_id: str) -> list[AlertView]:
        if self._gate(city_id) is not None:
            return []
        return list(dd.build_alerts(city_id))

    # ------------------------------------------------------------------ agents & models

    def get_agent_activity(self, city_id: str | None = None) -> AgentActivity:
        if city_id is not None:
            gate = self._gate(city_id)
            if gate is not None:
                return AgentActivity(availability=gate, origin="demo")
        return dd.build_agent_activity(city_id)

    def get_model_performance(self, city_id: str) -> ModelPerformance:
        gate = self._no_models(city_id)
        if gate is not None:
            return ModelPerformance(city_id=city_id, availability=gate, origin="demo")
        return dd.build_model_performance(city_id)

    def get_historical_analytics(
        self, city_id: str, start: datetime | None = None, end: datetime | None = None
    ) -> HistoricalAnalytics:
        gate = self._gate(city_id)
        if gate is not None:
            return HistoricalAnalytics(city_id=city_id, availability=gate, origin="demo")
        full = dd.build_analytics(city_id)
        if start is None and end is None:
            return full
        obs = [
            o
            for o in full.observations
            if (start is None or o.observed_at >= start) and (end is None or o.observed_at <= end)
        ]
        return full.model_copy(
            update={
                "observations": obs,
                "start": obs[0].observed_at if obs else start,
                "end": obs[-1].observed_at if obs else end,
            }
        )

    def get_explanations(self, city_id: str, output: Output) -> ExplanationBundle:
        out = Output(output)
        gate = self._no_models(city_id)
        if gate is not None:
            return ExplanationBundle(city_id=city_id, output=out, availability=gate, origin="demo")
        return dd.build_explanations(city_id, out)

    def get_drift_events(self, city_id: str) -> DriftSummary:
        gate = self._no_models(city_id)
        if gate is not None:
            return DriftSummary(city_id=city_id, availability=gate, origin="demo")
        return dd.build_drift(city_id)

    # ------------------------------------------------------------------ operations

    def get_system_health(self) -> SystemHealth:
        return dd.build_health()

    def get_cache_status(self, city_id: str) -> list[CacheStatus]:
        if dd.get_city(city_id) is None:
            return []
        return list(dd.build_cache(city_id))

    def request_refresh(self, city_id: str) -> RefreshResult:
        c = dd.get_city(city_id)
        if c is None:
            return RefreshResult(
                city_id=city_id, accepted=False, state="unavailable", message=dd.UNKNOWN_CITY
            )
        if not c.registered:
            return RefreshResult(
                city_id=city_id, accepted=False, state="unavailable", message=dd.NOT_ONBOARDED
            )
        ml = dd.build_cache(city_id)[0]
        if c.mode == "managed":
            return RefreshResult(
                city_id=city_id,
                accepted=False,
                state=ml.state,
                message="Managed city: refreshed by the scheduled pipeline. "
                "Re-read the latest cached results.",
            )
        if ml.state == "model_not_initialized" or not c.has_models:
            return RefreshResult(
                city_id=city_id,
                accepted=False,
                state=ml.state,
                message="AgentWeather models are not initialized. A refresh never trains a "
                "model; onboarding and training need an explicit operator action.",
            )
        if ml.state in ("expired", "refresh_required", "stale"):
            return RefreshResult(
                city_id=city_id,
                accepted=True,
                state="refresh_in_progress",
                message="Refresh simulated in demonstration mode; no external request was made.",
            )
        return RefreshResult(
            city_id=city_id,
            accepted=False,
            state=ml.state,
            message="Cached forecast is still valid.",
        )
