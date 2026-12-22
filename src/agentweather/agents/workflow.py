"""Stateful, bounded LangGraph weather intelligence."""

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import islice
from time import perf_counter
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from agentweather.agents.contracts import (
    Issue,
    Outcome,
    Report,
    Request,
    Response,
    SourceTerms,
    Stage,
    State,
    Trace,
)
from agentweather.agents.policy import UNITS, RiskPolicy, project, risks
from agentweather.core.http import ProviderError
from agentweather.core.logging import log_context
from agentweather.data.sources.records import SourceRecord
from agentweather.llm.groq import Generation
from agentweather.models.inference import ReferenceForecast
from agentweather.monitoring.telemetry import (
    DECISION_CODES,
    LlmMetric,
    RunMetric,
    StageMetric,
    safe_code,
)
from agentweather.schemas.cities import City
from agentweather.schemas.weather import Output, SourceKind

MAX_ADAPTERS = 4
MAX_RECORDS = 48
GRAPH_LIMIT = 12
logger = logging.getLogger(__name__)
RAIN_LIMIT = (
    "Experimental rain evidence is sparse. The +24h test had 14 wet hours in 1,290 predictions "
    "across two wet spells. SARIMAX Brier was 0.01295 versus 0.01085 for always dry. "
    "All three fitted families had zero recall at 0.5."
)
HEADLINES = {
    "available": ("Current conditions and provider outlook", "Weather overview"),
    "partial": ("Limited weather information", "Partial weather overview"),
    "unavailable": ("Weather information unavailable", "No eligible weather data"),
    "experimental": ("Historical ERA5 model replay", "Retrospective model evaluation"),
}
CURRENT_CORE = {Output.TEMPERATURE, Output.HUMIDITY, Output.WIND_SPEED}


def _missing(observations):
    return [
        output
        for output in Output
        if output != Output.RAIN_PROBABILITY
        and not any(getattr(item, output.value) is not None for item in observations)
    ]


def _status(reference, observations, external, issues, missing):
    if reference is not None:
        return "experimental"
    if not observations and not external:
        return "unavailable"
    degraded_data = any(
        issue.stage in ("acquire", "quality", "verify")
        and issue.code != "metadata_checkpoint_failed"
        for issue in issues
    )
    return (
        "partial"
        if degraded_data or CURRENT_CORE.intersection(missing) or not external
        else "available"
    )


@dataclass(frozen=True)
class Source:
    terms: SourceTerms
    fetch: Callable[[City], Iterable[SourceRecord]]


class WeatherWorkflow:
    def __init__(
        self,
        *,
        resolve_city: Callable[[str], City | None],
        policy: RiskPolicy,
        sources: tuple[Source, ...] = (),
        replay: Callable[[datetime, str], ReferenceForecast] | None = None,
        wording: Callable[[str, str], Generation] | None = None,
        checkpoint: Callable[[str, str, tuple[Trace, ...]], None] | None = None,
        telemetry: Callable[[RunMetric], None] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        if len(sources) > MAX_ADAPTERS:
            raise ValueError("too many provider operations")
        self.resolve_city = resolve_city
        self.sources = sources
        self.policy = policy
        self.replay = replay
        self.wording = wording
        self.checkpoint = checkpoint
        self.telemetry = telemetry
        self.clock = clock
        graph = StateGraph(State)
        for name in (
            "supervisor",
            "acquire",
            "quality",
            "forecast",
            "verify",
            "alert",
            "drift",
            "report",
        ):
            node = getattr(self, f"_{name}")
            graph.add_node(name, self._timed(name, node))
        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges(
            "supervisor",
            self._route,
            {
                "live": "acquire",
                "replay": "forecast",
                "unavailable": "report",
            },
        )
        graph.add_edge("acquire", "quality")
        graph.add_edge("quality", "forecast")
        graph.add_edge("forecast", "verify")
        graph.add_conditional_edges(
            "verify",
            lambda state: state["request"].mode,
            {
                "live": "alert",
                "replay": "drift",
            },
        )
        graph.add_edge("alert", "drift")
        graph.add_edge("drift", "report")
        graph.add_edge("report", END)
        self._graph = graph.compile()

    def invoke(self, request: Request) -> Response:
        validated = Request.model_validate(request.model_dump())
        state = {"request": validated, "execution_id": uuid4().hex, "issues": [], "trace": []}
        start = perf_counter()
        # Default LangSmith environment flags must not publish private provider data.
        try:
            with log_context(state["execution_id"]), tracing_context(enabled=False):
                completed = self._graph.invoke(state, config={"recursion_limit": GRAPH_LIMIT})
        except Exception:
            logger.error(
                "agent_execution_failed",
                extra={
                    "execution_id": state["execution_id"],
                    "failure_code": "execution_failed",
                    "status": "failed",
                },
            )
            if self.telemetry:
                self._emit(state, start, status="failed", issue_codes=("execution_failed",))
            raise
        if self.telemetry:
            response = completed["response"]
            self._emit(
                completed,
                start,
                status=response.status,
                wording=response.report.mode,
                llm=completed.get("llm_metric"),
                issue_codes=tuple(safe_code(issue.code) for issue in response.issues)[:64],
                missing=len(response.missing_observation_outputs)
                if validated.mode == "live"
                else None,
            )
        response = completed["response"]
        logger.info(
            "agent_completed",
            extra={
                "execution_id": state["execution_id"],
                "status": response.status,
                "duration_ms": (perf_counter() - start) * 1000,
                "stage_count": len(response.trace),
                "city_id": response.city.city_id if response.city else None,
                "correlation_id": state["execution_id"],
            },
        )
        return response

    @staticmethod
    def _timed(stage, node):
        def invoke(state):
            start = perf_counter()
            updates = node(state)
            duration = (perf_counter() - start) * 1000
            updates["stage_durations"] = state.get("stage_durations", {}) | {
                stage: duration,
            }
            trace = updates["trace"][-1]
            logger.log(
                logging.WARNING if trace.outcome == "failed" else logging.INFO,
                "agent_stage",
                extra={
                    "execution_id": state["execution_id"],
                    "stage": stage,
                    "status": trace.outcome,
                    "duration_ms": duration,
                    "failure_code": trace.code if trace.outcome == "failed" else None,
                },
            )
            if stage == "verify" and updates.get("reference") is not None:
                logger.info(
                    "inference_completed",
                    extra={
                        "execution_id": state["execution_id"],
                        "status": "experimental",
                        "forecast_points": len(updates["reference"].points),
                    },
                )
            return updates

        return invoke

    def _emit(self, state, start, **details):
        request = state["request"]
        if not state.get("city") or state["city"].city_id != request.city_id:
            if details["status"] == "failed":
                logger.warning("agent_execution_failed")
            return
        timings = state.get("stage_durations", {})
        try:
            self.telemetry(
                RunMetric(
                    kind="agents",
                    domain="retrospective_reference"
                    if request.mode == "replay"
                    else "private_review",
                    city_id=request.city_id,
                    execution_id=state["execution_id"],
                    at=self.clock(),
                    duration_ms=(perf_counter() - start) * 1000,
                    stages=tuple(
                        StageMetric(
                            stage=trace.stage,
                            outcome=trace.outcome,
                            duration_ms=timings[trace.stage],
                            code=trace.code if trace.code in DECISION_CODES else "other",
                        )
                        for trace in state["trace"]
                        if trace.stage in timings
                    ),
                    **(state.get("quality_counts", {}) | details),
                )
            )
        except (OSError, RuntimeError, ValueError):
            logger.warning("agent_telemetry_unavailable")

    def _decision(
        self, state: State, stage: Stage, outcome: Outcome, code: str, **updates
    ) -> State:
        trace = [*state["trace"], Trace(stage=stage, outcome=outcome, code=code, at=self.clock())]
        if self.checkpoint is not None:
            try:
                # Send only execution metadata with copies to keep callback mutation isolated.
                self.checkpoint(
                    state["execution_id"],
                    state["request"].city_id,
                    tuple(item.model_copy() for item in trace),
                )
            except (OSError, ValueError, RuntimeError):
                updates["issues"] = [
                    *updates.get("issues", state["issues"]),
                    Issue(stage=stage, code="metadata_checkpoint_failed"),
                ]
        return {"trace": trace, **updates}

    @staticmethod
    def _route(state: State) -> str:
        return state["request"].mode if state.get("city") is not None else "unavailable"

    def _supervisor(self, state: State) -> State:
        request = state["request"]
        if request.requested_at > self.clock() + timedelta(seconds=30):
            return self._decision(
                state,
                "supervisor",
                "failed",
                "future_request",
                city=None,
                issues=[Issue(stage="supervisor", code="future_request")],
            )
        try:
            city = self.resolve_city(request.city_id)
            city = City.model_validate(city.model_dump()) if city is not None else None
        except (OSError, ValueError, AttributeError, RuntimeError):
            city = None
        if city is None or city.city_id != request.city_id:
            return self._decision(
                state,
                "supervisor",
                "failed",
                "city_unavailable",
                city=None,
                issues=[Issue(stage="supervisor", code="city_unavailable")],
            )
        return self._decision(state, "supervisor", "completed", f"route_{request.mode}", city=city)

    def _acquire(self, state: State) -> State:
        records = []
        issues = list(state["issues"])
        for source in self.sources:
            try:
                records.extend(
                    (source.terms, item)
                    for item in list(islice(source.fetch(state["city"].model_copy()), MAX_RECORDS))
                )
            except ProviderError as exc:
                issues.append(
                    Issue(stage="acquire", code=exc.category.value, source=source.terms.provider)
                )
            except (OSError, TypeError, ValueError, RuntimeError):
                issues.append(
                    Issue(stage="acquire", code="adapter_failed", source=source.terms.provider)
                )
        if not self.sources:
            issues.append(Issue(stage="acquire", code="private_source_policy_disabled"))
        result = "partial" if issues and records else "failed" if issues else "completed"
        return self._decision(
            state, "acquire", result, "bounded_provider_operations", records=records, issues=issues
        )

    def _quality(self, state: State) -> State:
        observations, forecasts = {}, {}
        issues = list(state["issues"])
        refused = set()
        conflicts = set()
        rejected = 0
        now = self.clock()
        for terms, candidate in state["records"]:
            try:
                record = SourceRecord.model_validate(candidate.model_dump())
                # Ignore native future points beyond the requested coverage, and past outlook hours.
                if (
                    record.source_kind == SourceKind.EXTERNAL_FORECAST
                    and not now < record.valid_at <= now + timedelta(hours=24)
                ):
                    continue
                sample = project(record, terms, state["city"].city_id, now)
                target = (
                    forecasts
                    if sample.source_kind == SourceKind.EXTERNAL_FORECAST
                    else observations
                )
                key = (sample.source.provider, record.source_ref, sample.valid_at)
                if key in conflicts:
                    rejected += 1
                    continue
                old = target.get(key)
                if old is not None and old != sample:
                    del target[key]
                    conflicts.add(key)
                    refused.add(terms.provider)
                    rejected += 2
                else:
                    target[key] = sample
            except (AttributeError, TypeError, ValueError):
                refused.add(terms.provider)
                rejected += 1
        issues.extend(
            Issue(stage="quality", code="sample_rejected", source=source)
            for source in sorted(refused)
        )

        def ordered(items):
            return sorted(items.values(), key=lambda item: (item.valid_at, item.source.provider))

        return self._decision(
            state,
            "quality",
            "partial" if refused else "completed",
            "provenance_freshness_bounds",
            records=[],
            observations=ordered(observations),
            external_forecasts=ordered(forecasts),
            issues=issues,
            quality_counts={
                "received": len(state["records"]),
                "accepted": len(observations) + len(forecasts),
                "rejected": rejected,
            },
        )

    def _forecast(self, state: State) -> State:
        request = state["request"]
        if request.mode == "live":
            return self._decision(state, "forecast", "skipped", "operational_promotion_blocked")
        if self.replay is None:
            return self._decision(
                state,
                "forecast",
                "skipped",
                "reference_unconfigured",
                issues=[*state["issues"], Issue(stage="forecast", code="reference_unconfigured")],
            )
        try:
            reference = self.replay(request.replay_origin, request.city_id)
            return self._decision(
                state, "forecast", "completed", "reference_candidate_received", reference=reference
            )
        except (OSError, TypeError, ValueError, RuntimeError):
            return self._decision(
                state,
                "forecast",
                "failed",
                "reference_unavailable",
                issues=[*state["issues"], Issue(stage="forecast", code="reference_unavailable")],
            )

    def _verify(self, state: State) -> State:
        candidate = state.get("reference")
        if candidate is None:
            return self._decision(state, "verify", "completed", "no_experimental_candidate")
        try:
            checked = ReferenceForecast.model_validate(candidate.model_dump())
            # Rebuild nested points as plain data to enforce the complete original contract.
            if (
                checked.city_id != state["request"].city_id
                or checked.origin != state["request"].replay_origin
                or checked.timezone != state["city"].timezone
                or checked.generated_at > self.clock()
            ):
                raise ValueError("reference scope mismatch")
        except (AttributeError, ValueError, TypeError):
            return self._decision(
                state,
                "verify",
                "failed",
                "reference_rejected",
                reference=None,
                issues=[*state["issues"], Issue(stage="verify", code="reference_rejected")],
            )
        return self._decision(state, "verify", "completed", "reference_verified", reference=checked)

    def _alert(self, state: State) -> State:
        flags = risks(state.get("observations", []), self.policy, self.clock())
        return self._decision(state, "alert", "completed", "current_evidence_only", risks=flags)

    def _drift(self, state: State) -> State:
        return self._decision(state, "drift", "skipped", "no_eligible_operational_pairs")

    def _report(self, state: State) -> State:
        now = self.clock()
        observations = [item for item in state.get("observations", []) if now < item.usable_until]
        external = [item for item in state.get("external_forecasts", []) if now < item.usable_until]
        flags = [item for item in state.get("risks", []) if now < item.expires_at]
        issues = list(state["issues"])
        reference = state.get("reference")
        status = _status(reference, observations, external, issues, _missing(observations))
        headline, brief = HEADLINES[status]
        wording = "deterministic"
        usage = None
        if self.wording and status in ("available", "partial"):
            called_at = self.clock()
            try:
                answer = self.wording(
                    "Choose a report style. Return text exactly plain or brief.",
                    "A weather report is ready. Select one of the two allowed style IDs.",
                )
                if answer.status == "ok" and answer.text in ("plain", "brief"):
                    headline = brief if answer.text == "brief" else headline
                    wording = "groq_template"
                else:
                    code = str(answer.status)
                    allowed = {
                        "disabled",
                        "budget",
                        "rate_limit",
                        "timeout",
                        "network",
                        "missing_credentials",
                        "unsupported_configuration",
                        "server",
                        "authentication",
                    }
                    issues.append(
                        Issue(
                            stage="report",
                            code=code if code in allowed else "llm_candidate_rejected",
                        )
                    )
                if answer.status == "ok" and answer.model:
                    try:
                        usage = LlmMetric(
                            called_at=called_at,
                            model=answer.model,
                            latency_ms=answer.latency_ms,
                            prompt_tokens=answer.usage.prompt_tokens if answer.usage else None,
                            completion_tokens=answer.usage.completion_tokens
                            if answer.usage
                            else None,
                            status="success" if wording == "groq_template" else "fallback",
                        )
                    except ValueError:
                        pass
            except (AttributeError, OSError, TypeError, ValueError, RuntimeError, ProviderError):
                issues.append(Issue(stage="report", code="llm_unavailable"))
        now = self.clock()
        observations = [item for item in observations if now < item.usable_until]
        external = [item for item in external if now < item.usable_until]
        flags = [item for item in flags if now < item.expires_at]
        missing = _missing(observations)
        final_status = _status(reference, observations, external, issues, missing)
        if final_status != status:
            status = final_status
            headline = HEADLINES[status][0]
            wording = "deterministic"
        if reference:
            facts = ["The 24 hourly points are a historical ERA5 replay.", RAIN_LIMIT]
        elif observations or external:
            facts = [
                f"{len(observations)} current records and "
                f"{len(external)} native provider forecast points."
            ]
            latest = next(
                (item for item in reversed(observations) if item.temperature_c is not None), None
            )
            if latest:
                facts.append(
                    f"Current {latest.source.provider} estimate at {latest.valid_at.isoformat()} "
                    f"was {latest.temperature_c:g} °C."
                )
            temperatures = [
                item.temperature_c for item in external if item.temperature_c is not None
            ]
            if temperatures:
                facts.append(
                    f"Native OpenWeather outlook points range from {min(temperatures):g} "
                    f"to {max(temperatures):g} °C."
                )
            facts.extend(
                f"{flag.output.value} {flag.value:g} {UNITS[flag.output]} "
                "met a project screening threshold."
                for flag in flags
            )
        else:
            facts = ["No eligible weather data were available for this request."]
        updates = self._decision(state, "report", "completed", wording, issues=issues)
        report = Report(
            headline=headline,
            facts=facts,
            mode=wording,
            explanation="For review. Consult your local meteorological authority.",
        )
        response = Response(
            request_id=state["request"].request_id,
            execution_id=state["execution_id"],
            city=state.get("city"),
            requested_at=state["request"].requested_at,
            evaluated_at=now,
            status=status,
            observations=observations,
            external_forecasts=external,
            reference_forecast=reference,
            risks=flags,
            missing_observation_outputs=missing,
            uncertainty=[
                "Operational ML promotion is blocked.",
                *([RAIN_LIMIT] if reference else []),
                *(
                    ["Provider issuance is unknown for some outlook points."]
                    if any(item.issued_at is None for item in external)
                    else []
                ),
            ],
            issues=updates["issues"],
            trace=updates["trace"],
            report=report,
        )
        if usage and wording != "groq_template":
            usage = usage.model_copy(update={"status": "fallback"})
        return {
            **updates,
            "response": response,
            "llm_metric": usage.model_dump() if usage else None,
        }
