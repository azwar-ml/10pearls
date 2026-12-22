"""Closed, metadata-only telemetry for agent and ingestion executions."""

from collections import Counter
from typing import Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agentweather.agents.contracts import Stage
from agentweather.schemas.cities import CityId, is_synthetic_city
from agentweather.schemas.time import UtcTimestamp

Domain = Literal["private_review", "retrospective_reference", "dry_run"]
RunKind = Literal["agents", "ingestion"]
RunStatus = Literal["available", "partial", "unavailable", "experimental", "success", "failed"]
SAFE_CODES = frozenset(
    {
        "future_request",
        "city_unavailable",
        "metadata_checkpoint_failed",
        "adapter_failed",
        "private_source_policy_disabled",
        "sample_rejected",
        "reference_unconfigured",
        "reference_unavailable",
        "reference_rejected",
        "llm_candidate_rejected",
        "llm_unavailable",
        "disabled",
        "budget",
        "rate_limit",
        "timeout",
        "network",
        "missing_credentials",
        "unsupported_configuration",
        "server",
        "authentication",
        "invalid_request",
        "invalid_response",
        "unavailable",
        "retention_unapproved",
        "city_source_disabled",
        "provider_mismatch",
        "execution_failed",
        "pipeline_failed",
        "other",
    }
)
DECISION_CODES = SAFE_CODES | frozenset(
    {
        "route_live",
        "route_replay",
        "bounded_provider_operations",
        "provenance_freshness_bounds",
        "operational_promotion_blocked",
        "reference_candidate_received",
        "no_experimental_candidate",
        "reference_verified",
        "current_evidence_only",
        "no_eligible_operational_pairs",
        "groq_template",
        "deterministic",
    }
)


def safe_code(code: str) -> str:
    return code if code in SAFE_CODES else "other"


class StageMetric(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    stage: Stage
    outcome: Literal["completed", "partial", "skipped", "failed"]
    duration_ms: float = Field(ge=0, le=86_400_000, allow_inf_nan=False)
    code: str

    @field_validator("code")
    @classmethod
    def closed_decision(cls, code: str) -> str:
        if code not in DECISION_CODES:
            raise ValueError("unsupported stage decision")
        return code


class LlmMetric(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    called_at: UtcTimestamp
    provider: Literal["groq"] = "groq"
    model: Literal["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    latency_ms: float = Field(ge=0, le=86_400_000, allow_inf_nan=False)
    prompt_tokens: int | None = Field(default=None, ge=0, le=1_000_000)
    completion_tokens: int | None = Field(default=None, ge=0, le=1_000_000)
    status: Literal["success", "fallback"]


class RunMetric(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    kind: RunKind
    domain: Domain
    city_id: CityId
    execution_id: str = Field(pattern=r"^[a-f0-9]{16,64}$")
    at: UtcTimestamp
    status: RunStatus
    duration_ms: float = Field(ge=0, le=86_400_000, allow_inf_nan=False)
    stages: tuple[StageMetric, ...] = Field(default=(), max_length=8)
    issue_codes: tuple[str, ...] = Field(default=(), max_length=64)
    received: int | None = Field(default=None, ge=0)
    accepted: int | None = Field(default=None, ge=0)
    rejected: int | None = Field(default=None, ge=0)
    missing: int | None = Field(default=None, ge=0)
    missing_hour_slots: int | None = Field(default=None, ge=0)
    imputed: int | None = Field(default=None, ge=0)
    persisted: int | None = Field(default=None, ge=0)
    wording: Literal["deterministic", "groq_template"] | None = None
    llm: LlmMetric | None = None

    @field_validator("city_id")
    @classmethod
    def real_city(cls, city_id: str) -> str:
        if is_synthetic_city(city_id):
            raise ValueError("reserved fixture city")
        return city_id

    @field_validator("issue_codes")
    @classmethod
    def allowed_codes(cls, codes: tuple[str, ...]) -> tuple[str, ...]:
        if not set(codes) <= SAFE_CODES:
            raise ValueError("unsupported telemetry issue")
        return codes

    @model_validator(mode="after")
    def verify_scope(self) -> Self:
        if self.kind == "ingestion":
            if (
                self.domain == "retrospective_reference"
                or self.stages
                or self.wording
                or self.llm
                or self.status not in ("success", "partial", "unavailable", "failed")
            ):
                raise ValueError("invalid ingestion telemetry scope")
        elif (
            self.domain == "dry_run"
            or self.persisted is not None
            or self.imputed is not None
            or self.missing_hour_slots is not None
            or len({stage.stage for stage in self.stages}) != len(self.stages)
            or self.status
            not in (
                ("experimental", "unavailable", "failed")
                if self.domain == "retrospective_reference"
                else ("available", "partial", "unavailable", "failed")
            )
            or (
                self.domain == "retrospective_reference"
                and any(
                    value is not None
                    for value in (self.received, self.accepted, self.rejected, self.missing)
                )
            )
        ):
            raise ValueError("invalid graph telemetry scope")
        if self.llm is not None and (
            self.domain != "private_review" or self.llm.called_at > self.at
        ):
            raise ValueError("invalid LLM telemetry scope")
        return self


def _latency(values: list[float]) -> dict:
    return {
        "sample_count": len(values),
        "p50_ms": float(np.percentile(values, 50)) if values else None,
        "p95_ms": float(np.percentile(values, 95)) if values else None,
        "max_ms": max(values, default=None),
    }


def summarize(runs: list[RunMetric], *, city_id: str, kind: RunKind, domain: Domain) -> dict:
    runs = [RunMetric.model_validate(run.model_dump()) for run in runs]
    if any((run.city_id, run.kind, run.domain) != (city_id, kind, domain) for run in runs):
        raise ValueError("mixed telemetry scope")
    stages = {}
    for label in sorted({stage.stage for run in runs for stage in run.stages}):
        items = [stage for run in runs for stage in run.stages if stage.stage == label]
        stages[label] = _latency([item.duration_ms for item in items]) | {
            "outcomes": dict(Counter(item.outcome for item in items)),
            "decisions": dict(Counter(item.code for item in items)),
        }
    counts = {}
    for key in (
        "received",
        "accepted",
        "rejected",
        "missing",
        "missing_hour_slots",
        "imputed",
        "persisted",
    ):
        values = [getattr(run, key) for run in runs if getattr(run, key) is not None]
        counts[key] = {"total": sum(values) if values else None, "measured_runs": len(values)}
    return {
        "state": "observed" if runs else "unavailable",
        "status_counts": dict(Counter(run.status for run in runs)),
        "issue_counts": dict(Counter(code for run in runs for code in run.issue_codes)),
        "latency": _latency([run.duration_ms for run in runs]),
        "stage_metrics": stages,
        "wording_counts": dict(Counter(run.wording for run in runs if run.wording)),
        "counts": counts,
        "latest_execution_at": max((run.at for run in runs), default=None),
    }
