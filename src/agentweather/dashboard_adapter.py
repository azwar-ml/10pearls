"""Read-only boundary for dashboard v1 and explicitly retrospective review data."""

import hashlib
import json
import re
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic
from uuid import uuid4

import pandas as pd

from agentweather.agents.contracts import Request, Response
from agentweather.agents.policy import UNITS
from agentweather.core.exceptions import MissingCredentialsError
from agentweather.core.settings import Settings
from agentweather.data.backfill import read_historical_policy
from agentweather.models.reference import calendar
from agentweather.monitoring.contracts import MonitoringReport
from agentweather.monitoring.drift import FEATURE_NAMES
from agentweather.monitoring.ledger import LocalLedger
from agentweather.schemas.agents import AgentName
from agentweather.schemas.cities import CityMode, Location, OnboardingStatus, is_synthetic_city
from agentweather.schemas.weather import Output

_SAFE_IO = (OSError, ValueError, KeyError, TypeError, RuntimeError, AttributeError)
_PROVIDERS = {
    "openweather": "OpenWeather",
    "aqicn": "AQICN",
    "open_meteo": "Open-Meteo",
    "hopsworks": "Hopsworks",
    "groq": "Groq",
}
_CATEGORIES = {
    Output.AQI: "aqi",
    Output.TEMPERATURE: "temperature",
    Output.PRECIPITATION: "precipitation",
    Output.RAIN_PROBABILITY: "precipitation",
    Output.HUMIDITY: "humidity",
    Output.UV: "uv",
    Output.WIND_SPEED: "wind",
    Output.WIND_DIRECTION: "wind",
}
_STAGE_AGENTS = {
    "supervisor": AgentName.FORECAST,
    "acquire": AgentName.FORECAST,
    "quality": AgentName.FORECAST,
    "forecast": AgentName.FORECAST,
    "verify": AgentName.FORECAST,
    "alert": AgentName.ALERT,
    "report": AgentName.WEATHER_REPORT,
    "drift": AgentName.DRIFT,
}
_NO_DATA = "No eligible private provider snapshot is available for this city."
_CHAMPION = "Operational model promotion is blocked. Archived experiments are separate."
_REVIEW = "Retrospective evidence requires the dashboard's private review view."
_BASE = Path("artifacts/system-audit")
_RUN = "427a9001954221c3"
_DATASET = "lahore-era5-2025-v1-54fa711c9cc18ec7"
_MODEL_SHA = "82ba51c6c1030f386a89dd69ce84d1a1cbdea7c8e1c6d5fbf502277c5eab90d5"
_DATA_SHA = "d66d51a671659e880ed4c7468aaef4acde455bcacb85dff379c1f246484b57fc"
_CITY = "ow-2232adbc036f53fd6a87dda3"
_REPLAY_TTL_SECONDS = 300
_DIAGNOSTICS_TTL_SECONDS = 15
_REVIEW_SHA = {
    "monitoring-review.json": "ad8f6b7c986389d28c213f2c09345eb8154e5a14880fefd5fe78f625b9a1f697",
    "graph-replay.json": "8b8dcea91b869320b730f549c69c55d82ee8bfc6003ab29806eb3e84b9fec4f1",
    "eda/summary.json": "e1498f126eda95d11cd79bd1ddfd468ec4a5f121de244afaecb90528d215811a",
}
_AQICN_PROBE_SHA = "b70b646cc723d1e4cbd937612caddd23a1d3d46ad9e4e2d43e09398e5f575da4"


def _read(path: Path, digest: str, limit: int = 16_000_000):
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("review artifact size or digest mismatch")
    return json.loads(raw.decode("utf-8-sig"))


def _clock() -> datetime:
    return datetime.now(UTC)


class LiveDashboardDataService:
    """A dashboard v1 implementation with optional trusted private read ports.

    Snapshot/search callbacks are operator-owned. Render methods never fetch provider
    data. An explicit refresh callback is allowed only when the caller has rights
    for the snapshot location and its retention period.
    """

    mode = "live"

    def __init__(
        self,
        *,
        settings: Settings,
        catalog: Iterable,
        ledger: LocalLedger,
        clock: Callable[[], datetime] = _clock,
        snapshot: Callable[[str], Response | None] | None = None,
        search: Callable[[str, str | None], list[Location]] | None = None,
        refresh: Callable[[str], bool] | None = None,
        review_root: Path = _BASE,
        artifact_root: Path = Path("artifacts"),
        registry: Callable[[], Iterable] | None = None,
    ):
        # The web presentation package is optional for backend CLI deployments.
        from dashboard.services import contracts as c

        self.c = c
        self._settings, self._clock, self._ledger = settings, clock, ledger
        self._snapshot, self._search, self._refresh = snapshot, search, refresh
        self._review_root, self._artifact_root = review_root, artifact_root
        self._registry = registry
        self._lock = Lock()
        self._preview = {}
        self._last_refresh = {}
        self._refresh_slot = BoundedSemaphore(1)
        self._replay_slot = BoundedSemaphore(1)
        self._model_cache = None
        self._diagnostics_cache = None
        self._catalog = {}
        for location, mode in catalog:
            city = self._metadata(location, mode)
            self._catalog[city.city_id] = city

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        config: Path = Path("configs"),
        ledger_path: Path | None = None,
        review_root: Path | None = None,
        artifact_root: Path | None = None,
        **ports,
    ):
        locations = read_historical_policy(config).cities
        return cls(
            settings=settings,
            ledger=LocalLedger(ledger_path or settings.dashboard_ledger_path),
            review_root=review_root or settings.dashboard_review_root,
            artifact_root=artifact_root or settings.dashboard_artifact_root,
            catalog=[
                (city, CityMode.MANAGED if name == "lahore" else CityMode.ON_DEMAND)
                for name, city in locations.items()
            ],
            **ports,
        )

    def _metadata(
        self,
        location: Location,
        mode: CityMode,
        *,
        active=False,
        status=OnboardingStatus.PENDING,
        sources=None,
    ):
        parsed = Location.model_validate(location.model_dump())
        if is_synthetic_city(parsed.city_id):
            raise ValueError("reserved fixture city")
        return self.c.CitySummary(
            city_id=parsed.city_id,
            name=parsed.city_name,
            country_code=parsed.country_code,
            country_name={"PK": "Pakistan", "GB": "United Kingdom"}.get(
                parsed.country_code, parsed.country_code
            ),
            latitude=parsed.latitude,
            longitude=parsed.longitude,
            timezone=parsed.timezone,
            region=parsed.region,
            active=active,
            mode=mode,
            onboarding_status=status,
            lifecycle="initializing",
            source_capabilities=sources or {},
        )

    def now(self):
        return self._clock()

    @property
    def _private_review_enabled(self) -> bool:
        return self._settings.app_env != "production"

    def list_cities(self):
        if not self._private_review_enabled:
            return []
        if self._registry:
            try:
                return [
                    self._metadata(
                        city,
                        city.mode,
                        active=city.active,
                        status=city.onboarding_status,
                        sources=city.source_capabilities,
                    )
                    for city in self._registry()
                    if not is_synthetic_city(city.city_id)
                ]
            except _SAFE_IO:
                return []
        return [city.model_copy(deep=True) for city in self._catalog.values()]

    def get_city_metadata(self, city_id):
        if not self._private_review_enabled or is_synthetic_city(city_id):
            return None
        city = next((item for item in self.list_cities() if item.city_id == city_id), None)
        if city:
            return city
        with self._lock:
            item = self._preview.get(city_id)
            return item[1].model_copy(deep=True) if item and item[0] > self.now() else None

    def search_cities(self, query, country_code=None):
        query = query.strip()[:80]
        if not self._private_review_enabled:
            return self.c.CitySearchResult(
                query=query, candidates=[], message="Private city search is disabled."
            )
        cities = self.list_cities()
        result = [
            city
            for city in cities
            if query
            and query.casefold() in city.name.casefold()
            and (country_code is None or country_code.upper() == city.country_code)
        ]
        registered = [city.city_id for city in cities]
        message = None
        if self._search and query:
            try:
                fetched = [
                    self._metadata(location, CityMode.ON_DEMAND)
                    for location in self._search(query, country_code)[:5]
                    if not is_synthetic_city(location.city_id)
                    and (country_code is None or location.country_code == country_code.upper())
                ]
                visible = {item.city_id: item for item in fetched}
                visible.update({item.city_id: item for item in result})
                result = list(visible.values())[:5]
                with self._lock:
                    now = self.now()
                    self._preview = {
                        key: item for key, item in self._preview.items() if item[0] > now
                    }
                    for item in result:
                        if item.city_id not in registered:
                            self._preview[item.city_id] = (now + timedelta(minutes=5), item)
                    while len(self._preview) > 128:
                        del self._preview[next(iter(self._preview))]
            except _SAFE_IO:
                message = "Geocoding unavailable. Showing matching local cities only."
        elif not result:
            message = "No matching local city. Private provider geocoding is disabled."
        return self.c.CitySearchResult(
            query=query,
            candidates=result[:5],
            registered_ids=registered,
            message=message,
        )

    def _response(self, city_id):
        city = self.get_city_metadata(city_id)
        if not self._snapshot or city is None:
            return None
        try:
            raw = self._snapshot(city_id)
            if raw is None:
                return None
            response = Response.model_validate(raw.model_dump())
            if (
                response.city
                and response.city.city_id == city_id
                and response.city.timezone == city.timezone
                and response.city.latitude == city.latitude
                and response.city.longitude == city.longitude
                and response.status in ("available", "partial")
                and response.evaluated_at <= self.now()
            ):
                return response
        except _SAFE_IO:
            pass
        return None

    def _samples(self, response, field):
        now = self.now()
        return (
            [item for item in getattr(response, field) if item.usable_until > now]
            if response
            else []
        )

    def get_current_conditions(self, city_id):
        rows = self._samples(self._response(city_id), "observations")
        item = max(
            (row for row in rows if row.product == "weather"),
            key=lambda x: x.valid_at,
            default=None,
        )
        if item is None:
            return self.c.CurrentConditions(
                city_id=city_id,
                availability=self.c.unavailable(_NO_DATA),
                origin="unavailable",
                provider="none",
            )
        return self.c.CurrentConditions(
            city_id=city_id,
            availability=self.c.Availability(
                state="partial",
                reason="Provider estimate. Daily extrema are unavailable.",
            ),
            origin="observation",
            provider=item.source.attribution,
            source_kind=item.source_kind,
            observed_at=item.valid_at,
            feels_like_c=item.feels_like_c,
            **{out.value: getattr(item, out.value) for out in Output},
        )

    def get_forecast(self, city_id):
        response = self._response(city_id)
        rows = [
            item
            for item in self._samples(response, "external_forecasts")
            if item.source.provider == "openweather" and item.product == "forecast"
        ]
        if not rows:
            return self.c.ForecastBundle(
                city_id=city_id,
                availability=self.c.unavailable(_CHAMPION + " " + _NO_DATA),
                origin="unavailable",
                provider="none",
            )
        series = {}
        for out in Output:
            points = [
                self.c.SeriesPoint(at=item.valid_at, value=getattr(item, out.value))
                for item in rows
                if getattr(item, out.value) is not None
            ]
            if points:
                unit = "mm / 3 h" if out == Output.PRECIPITATION else UNITS[out]
                series[out] = self.c.OutputSeries(output=out, unit=unit, forecast=points)
        timestamps = {item.issued_at for item in rows}
        return self.c.ForecastBundle(
            city_id=city_id,
            provider=rows[0].source.attribution,
            origin="provider_forecast",
            availability=self.c.Availability(
                state="partial",
                reason="Native provider points. Operational ML is unavailable.",
            ),
            run_id=response.execution_id,
            series=series,
            issued_at=timestamps.pop() if len(timestamps) == 1 else None,
        )

    def get_air_quality(self, city_id):
        rows = self._samples(self._response(city_id), "observations")
        item = max(
            (row for row in rows if row.aqi is not None),
            key=lambda x: (x.source.provider == "aqicn", x.valid_at),
            default=None,
        )
        if item is None:
            return self.c.AirQualityReport(
                city_id=city_id,
                availability=self.c.unavailable(_NO_DATA),
                origin="unavailable",
                provider="none",
            )
        return self.c.AirQualityReport(
            city_id=city_id,
            availability=self.c.Availability(
                state="partial",
                reason="Single source and scale. No operational AQI forecast.",
            ),
            origin="observation",
            provider=item.source.attribution,
            source_kind=item.source_kind,
            observed_at=item.valid_at,
            aqi=item.aqi,
            aqi_scale=item.aqi_scale,
        )

    def get_aqicn_diagnostics(self, city_id):
        """Historical QA evidence is separate from live city source capabilities."""
        rows = self._samples(self._response(city_id), "observations")
        station = next((item for item in reversed(rows) if item.source.provider == "aqicn"), None)
        if station:
            return {
                "state": "available",
                "city_id": city_id,
                "observed_at": station.valid_at.isoformat(),
                "expires_at": station.usable_until.isoformat(),
            }
        result = {"state": "unavailable", "city_id": city_id, "historical_checks": []}
        if city_id != _CITY or not self._private_review_enabled:
            return result
        try:
            path = self._artifact_root / "phase01/connectivity-20261222T071335664899Z.json"
            probes = _read(path, _AQICN_PROBE_SHA)
            result["historical_checks"] = [
                {
                    "checked_at": item["timestamp"],
                    "check": item["capability"],
                    "reason": item["evidence"]["reason"],
                }
                for item in probes
                if item["provider"] == "aqicn"
                and item["evidence"]["reason"] in ("station_outside_radius", "stale_observation")
            ]
        except _SAFE_IO:
            pass
        return result

    def get_weather_report(self, city_id):
        response = self._response(city_id)
        all_rows = response.observations + response.external_forecasts if response else []
        if not all_rows or any(item.usable_until <= self.now() for item in all_rows):
            return self.c.WeatherReport(city_id=city_id, availability=self.c.unavailable(_NO_DATA))
        style_selected = response.report.mode == "groq_template"
        reason = "Private screening summary. Nonofficial."
        if style_selected:
            reason += " Groq selected a fixed template style. The facts use deterministic wording."
        return self.c.WeatherReport(
            city_id=city_id,
            availability=self.c.Availability(
                state="partial",
                reason=reason,
            ),
            report_id=response.execution_id,
            # Dashboard v1 uses "llm" for model-written prose, which style selection is not.
            generation=None if style_selected else "deterministic_fallback",
            generated_at=response.evaluated_at,
            headline=response.report.headline,
            summary=" ".join(response.report.facts),
            forecast_run_id=response.execution_id,
        )

    def get_alerts(self, city_id):
        response = self._response(city_id)
        return [
            self.c.AlertView(
                alert_id=f"{risk.risk_id}-{audience}",
                city_id=city_id,
                rule_id=risk.rule_id,
                category=_CATEGORIES[risk.output],
                severity=risk.severity,
                audience=audience,
                title="Current-condition screening",
                origin="observation",
                message=f"{risk.source.attribution}. {risk.value:g} {UNITS[risk.output]} "
                f"met the {risk.threshold:g} threshold. {risk.limitation}",
                issued_at=response.evaluated_at,
                valid_from=risk.valid_at,
                valid_until=risk.expires_at,
                forecast_run_id=response.execution_id,
            )
            for risk in (response.risks if response else ())
            if risk.valid_at <= self.now() < risk.expires_at
            for audience in risk.audiences
        ]

    def get_cache_status(self, city_id):
        if self.get_city_metadata(city_id) is None:
            return []
        return [
            self.c.CacheStatus(
                city_id=city_id,
                state="model_not_initialized",
                product="ml_forecast",
                provider="agentweather",
                origin="unavailable",
                note=_CHAMPION,
            )
        ]

    def request_refresh(self, city_id):
        city = self.get_city_metadata(city_id)
        allowed = city and city.active and city.mode == CityMode.ON_DEMAND and self._refresh
        accepted = False
        message = "No approved on-demand refresh binding for this city."
        if allowed:
            existing = self._response(city_id)
            if self._samples(existing, "observations") or self._samples(
                existing, "external_forecasts"
            ):
                return self.c.RefreshResult(
                    city_id=city_id,
                    accepted=False,
                    state="fresh",
                    message="The approved snapshot is still usable.",
                )
            with self._lock:
                now = self.now()
                self._last_refresh = {
                    key: stamp
                    for key, stamp in self._last_refresh.items()
                    if now - stamp < timedelta(minutes=5)
                }
                last = self._last_refresh.get(city_id)
                if last is not None or not self._refresh_slot.acquire(blocking=False):
                    return self.c.RefreshResult(
                        city_id=city_id,
                        accepted=False,
                        state="unavailable",
                        message="Refresh attempt temporarily rate limited.",
                    )
                self._last_refresh[city_id] = now
            try:
                accepted = bool(self._refresh(city_id))
                message = "Refresh requested." if accepted else "Refresh unavailable."
            except _SAFE_IO:
                message = "The private refresh service was unavailable."
            finally:
                self._refresh_slot.release()
        return self.c.RefreshResult(
            city_id=city_id,
            accepted=accepted,
            state="refresh_in_progress" if accepted else "unavailable",
            message=message,
        )

    def _events(self, city_id, kind="agents"):
        if not self._private_review_enabled:
            return []
        now = self.now()
        try:
            return self._ledger.read(
                city_id=city_id,
                kind=kind,
                domain="private_review",
                start=now - timedelta(hours=24),
                end=now,
                limit=30,
            )[0]
        except _SAFE_IO:
            return []

    def get_agent_activity(self, city_id=None):
        selected = (
            [city_id]
            if city_id and self.get_city_metadata(city_id)
            else ([city.city_id for city in self.list_cities()] if city_id is None else [])
        )
        rows = sorted(
            [run for ident in selected for run in self._events(ident)],
            key=lambda item: item.at,
            reverse=True,
        )
        if not rows:
            return self.c.AgentActivity(
                availability=self.c.unavailable("No private agent runs."), origin="unavailable"
            )
        stage_times = {
            (row.get("execution_id"), row.get("stage")): at
            for at, row in self._diagnostics()
            if row.get("event") == "agent_stage"
        }
        events = [
            self.c.AgentEvent(
                decided_at=stage_times.get((run.execution_id, stage.stage), run.at),
                run_id=run.execution_id,
                city_id=run.city_id,
                agent=_STAGE_AGENTS[stage.stage],
                decision_type=stage.stage,
                rule_id=stage.code,
                decision=stage.code.replace("_", " "),
                outcome=stage.outcome,
                status="completed" if stage.outcome == "partial" else stage.outcome,
                duration_ms=stage.duration_ms,
            )
            for run in rows
            for stage in run.stages
        ]
        return self.c.AgentActivity(
            availability=self.c.Availability(
                state="partial",
                reason="Local diagnostics. Times without a stage log use run completion.",
            ),
            origin="unavailable",
            last_run_id=rows[0].execution_id,
            events=events,
            llm_calls=[
                self.c.LlmCall(run_id=run.execution_id, **run.llm.model_dump())
                for run in rows
                if run.llm is not None
            ],
            graph_nodes=[
                self.c.GraphNode(
                    node_id=stage.stage,
                    label=stage.stage.title(),
                    kind="router" if stage.stage == "supervisor" else "agent",
                    status="completed" if stage.outcome == "partial" else stage.outcome,
                    duration_ms=stage.duration_ms,
                )
                for stage in rows[0].stages
            ],
            graph_edges=[
                self.c.GraphEdge(source=left.stage, target=right.stage, taken=True)
                for left, right in zip(rows[0].stages[:-1], rows[0].stages[1:], strict=True)
            ],
        )

    def get_model_performance(self, city_id):
        return self.c.ModelPerformance(
            city_id=city_id, availability=self.c.unavailable(_REVIEW), origin="unavailable"
        )

    def get_historical_analytics(self, city_id, start=None, end=None):
        return self.c.HistoricalAnalytics(
            city_id=city_id,
            availability=self.c.unavailable(_REVIEW),
            origin="unavailable",
            start=start,
            end=end,
        )

    def get_explanations(self, city_id, output):
        return self.c.ExplanationBundle(
            city_id=city_id,
            output=output,
            availability=self.c.unavailable(_REVIEW),
            origin="unavailable",
            unsupported_note=(
                "No supported explanation for this target."
                if output
                in (
                    Output.AQI,
                    Output.UV,
                    Output.WIND_DIRECTION,
                )
                else None
            ),
        )

    def get_drift_events(self, city_id):
        return self.c.DriftSummary(
            city_id=city_id,
            availability=self.c.unavailable("Operational drift is not assessed."),
            origin="unavailable",
            model_drift_status="insufficient_data",
            data_drift_status="insufficient_data",
        )

    def _diagnostics(self):
        path = self._settings.log_directory / "agentweather.jsonl"
        with self._lock:
            try:
                stamp = path.stat()
                identity = (path, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns)
            except OSError:
                self._diagnostics_cache = None
                return []
            cached = self._diagnostics_cache
            now = monotonic()
            if cached and cached[0] == identity and now < cached[1]:
                return cached[2]
            records = self._read_diagnostics(path)
            self._diagnostics_cache = (identity, now + _DIAGNOSTICS_TTL_SECONDS, records)
            return records

    def _read_diagnostics(self, path):
        records = []
        try:
            with path.open("rb") as stream:
                offset = max(0, path.stat().st_size - 250_000)
                stream.seek(offset)
                if offset:
                    stream.readline()
                for line in stream:
                    try:
                        row = json.loads(line)
                        stamp = datetime.fromisoformat(row["timestamp"])
                        if self.now() - timedelta(hours=24) <= stamp <= self.now():
                            records.append((stamp, row))
                    except (ValueError, TypeError, KeyError, AttributeError):
                        continue
        except OSError:
            pass
        return records

    def _provider_health(self, diagnostics):
        records = {}
        for stamp, row in diagnostics:
            provider = row.get("provider")
            if (
                row.get("event") == "provider_request"
                and isinstance(provider, str)
                and provider in _PROVIDERS
                and row.get("status") in ("ok", "failed")
            ):
                records.setdefault(provider, []).append((stamp, row))
        outputs = []
        for key, provider in _PROVIDERS.items():
            attempts = sorted(records.get(key, ()), key=lambda item: item[0])
            good = [stamp for stamp, row in attempts if row.get("status") == "ok"]
            duration = attempts[-1][1].get("duration_ms") if attempts else None
            duration = duration if type(duration) in (int, float) and 0 <= duration <= 1e9 else None
            status = "unknown"
            if key != "open_meteo" and not attempts:
                try:
                    self._settings.require_credentials(key)
                except MissingCredentialsError:
                    status = "not_configured"
            outputs.append(
                self.c.ProviderHealth(
                    provider=provider,
                    status=status,
                    last_success_at=max(good, default=None),
                    latency_ms=duration,
                    quota_note=(
                        f"{len(attempts)} retained local attempts. Service health unverified."
                        if attempts
                        else "No recent local attempt evidence. No probe was issued."
                    ),
                )
            )
        return outputs

    def get_system_health(self):
        if not self._private_review_enabled:
            return self.c.SystemHealth(
                availability=self.c.unavailable("Private diagnostics are disabled."),
                origin="unavailable",
            )
        cities = self.list_cities()
        diagnostics = self._diagnostics()
        providers = self._provider_health(diagnostics)
        start_times = {
            row.get("run_id"): stamp
            for stamp, row in diagnostics
            if row.get("event") == "pipeline_started" and isinstance(row.get("run_id"), str)
        }
        statuses = {
            "success": "succeeded",
            "partial": "partial",
            "failed": "failed",
            "unavailable": "skipped",
        }
        runs = [
            self.c.PipelineRun(
                run_id=item.execution_id,
                job_type="ingestion",
                started_at=start_times[item.execution_id],
                completed_at=item.at,
                status=statuses[item.status],
                cities=1,
                records=item.accepted or 0,
                failures=len(item.issue_codes),
            )
            for city in cities
            for item in self._events(city.city_id, "ingestion")
            if item.execution_id in start_times and start_times[item.execution_id] <= item.at
        ]
        safe_events = {
            "provider_request",
            "agent_completed",
            "pipeline_completed",
            "pipeline_failed",
            "monitoring_completed",
            "explainability_completed",
            "agent_execution_failed",
        }
        return self.c.SystemHealth(
            availability=self.c.Availability(
                state="partial",
                reason="Local diagnostic evidence. Cloud uptime and quotas are unverified.",
            ),
            origin="unavailable",
            providers=providers,
            pipeline_runs=runs,
            logs=[
                self.c.LogEntry(
                    at=stamp,
                    level=row["level"],
                    component="AgentWeather",
                    message=row["event"].replace("_", " "),
                    city_id=row.get("city_id") if row.get("city_id") in self._catalog else None,
                    run_id=ident
                    if isinstance(ident := row.get("run_id", row.get("execution_id")), str)
                    and re.fullmatch(r"[a-f0-9]{16,64}", ident)
                    else None,
                )
                for stamp, row in diagnostics[-100:]
                if isinstance(row.get("event"), str)
                and row["event"] in safe_events
                and row.get("level") in ("DEBUG", "INFO", "WARNING", "ERROR")
                and (row.get("city_id") is None or isinstance(row["city_id"], str))
            ],
            managed_cities=sum(city.mode == CityMode.MANAGED for city in cities),
            on_demand_cities=sum(city.mode == CityMode.ON_DEMAND for city in cities),
            training_status="Production promotion and retraining are blocked.",
        )

    def get_review_evidence(self, city_id):
        """Private v1 extension. Keep archived numbers outside operational view models."""
        if city_id != _CITY or not self.get_city_metadata(city_id):
            return None
        try:
            report = MonitoringReport.model_validate(self._artifact("monitoring-review.json"))
            if (
                not report.reference
                or report.city_id != city_id
                or report.reference.run_id != _RUN
                or report.reference.report_sha256 != _MODEL_SHA
                or report.reference.dataset_manifest_sha256 != _DATA_SHA
            ):
                return None
        except _SAFE_IO:
            return None
        evidence = {
            "schema_version": 1,
            "city_id": city_id,
            "domain": "retrospective_era5_reference",
            "promotion": "blocked",
            "attribution": "Open-Meteo ERA5 / Copernicus Climate Change Service",
            "source_link": "https://open-meteo.com/en/licence",
            "monitoring": report.model_dump(mode="json"),
        }
        try:
            replay = Response.model_validate(self._artifact("graph-replay.json"))
            if (
                replay.status == "experimental"
                and replay.city.city_id == city_id
                and replay.reference_forecast.run_id == _RUN
                and replay.reference_forecast.dataset_version == _DATASET
            ):
                evidence["archived_replay"] = replay.reference_forecast.model_dump(mode="json")
        except _SAFE_IO:
            pass
        try:
            path = self._artifact_root / "phase04" / _CITY / _RUN / "evaluation.json"
            original = path.read_bytes()
            if hashlib.sha256(original).hexdigest() == _MODEL_SHA:
                evidence["evaluation"] = json.loads(original)
        except _SAFE_IO:
            pass
        try:
            archive = self._artifact("eda/summary.json")
            if (
                archive["city_id"] == city_id
                and archive["dataset_version"] == _DATASET
                and archive["data_class"] == "real"
                and archive["schema_version"] == 1
                and all(
                    item["provider"] == "open_meteo"
                    and item["source_kind"] == "reanalysis"
                    and item["source_ref"] == "era5"
                    for item in archive["series"].values()
                )
            ):
                evidence["historical_analytics"] = archive
        except _SAFE_IO:
            pass
        windows = report.reference.windows
        windows_values = {
            name: calendar(
                pd.date_range(start, end, freq="h", inclusive="left"),
                "Asia/Karachi",
            )[::6]
            for name, start, end in (
                ("reference", windows.start, windows.recent_start),
                ("recent", windows.recent_start, windows.end),
            )
        }
        evidence["calendar_feature_samples"] = [
            {
                "feature": feature,
                "sample_stride_hours": 6,
                **{name: plane[:, index].tolist() for name, plane in windows_values.items()},
            }
            for index, feature in enumerate(FEATURE_NAMES)
        ]
        return evidence

    def _artifact(self, name):
        return _read(self._review_root / name, _REVIEW_SHA[name])

    def _replay_engine(self, city, family):
        from agentweather.models.inference import FAMILIES, LocalReferenceModels, ReferenceInference
        from agentweather.models.reference import SUPPORTED

        if family not in FAMILIES:
            raise ValueError("Unsupported replay family.")
        model_root = self._artifact_root / "phase04" / _CITY / _RUN
        manifest = self._artifact_root / "phase03" / "datasets" / _DATASET / "manifest.json"
        binary = "weights.pt" if family == "lstm" else "model.pkl"
        paths = [manifest, model_root / "evaluation.json"]
        paths.extend(
            model_root / output / family / name
            for output in SUPPORTED
            for name in ("model.json", binary)
        )
        file_revisions = tuple(
            (path.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ino)
            for path in paths
            for stat in (path.stat(),)
        )
        key = (city.city_id, city.timezone, family, _MODEL_SHA, _DATA_SHA, file_revisions)
        cached = self._model_cache
        if cached and cached[0] == key and monotonic() < cached[1]:
            return cached[2]
        self._model_cache = None
        inventory = LocalReferenceModels(model_root, report_sha256=_MODEL_SHA, city_id=city.city_id)
        engine = ReferenceInference(
            inventory,
            family=family,
            timezone=city.timezone,
            dataset_manifest=manifest,
            dataset_manifest_sha256=_DATA_SHA,
        )
        self._model_cache = (key, monotonic() + _REPLAY_TTL_SECONDS, engine)
        return engine

    def replay(self, city_id: str, origin: datetime, *, family="random_forest"):
        """Explicit private execution. This never supplies get_forecast or sends alerts."""
        from agentweather.agents.policy import load_risk_policy
        from agentweather.agents.workflow import WeatherWorkflow

        city = self.get_city_metadata(city_id)
        if city is None or city_id != _CITY or not self._replay_slot.acquire(blocking=False):
            return None
        try:
            request = Request(
                request_id=uuid4().hex,
                city_id=city_id,
                requested_at=self.now(),
                mode="replay",
                replay_origin=origin,
            )
            inference = self._replay_engine(city, family)
            location = Location(
                city_id=city_id,
                city_name=city.name,
                country_code=city.country_code,
                timezone=city.timezone,
                latitude=city.latitude,
                longitude=city.longitude,
            )
            graph = WeatherWorkflow(
                resolve_city=lambda key: location.as_city() if key == city_id else None,
                replay=lambda stamp, key: inference.predict(stamp, city_id=key),
                policy=load_risk_policy(Path("configs")),
                clock=self.now,
                telemetry=self._ledger.append,
            )
            return graph.invoke(request)
        except (*_SAFE_IO, ImportError):
            self._model_cache = None
            return None
        finally:
            self._replay_slot.release()
