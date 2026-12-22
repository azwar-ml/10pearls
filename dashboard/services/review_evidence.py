"""Read the private, city-scoped extension independently of operational view models."""

from __future__ import annotations

from collections.abc import Mapping
from time import monotonic
from typing import Literal

import streamlit as st
from pydantic import BaseModel, Field, ValidationError

from agentweather.models.inference import ReferenceForecast
from agentweather.monitoring.contracts import MonitoringReport, ReferenceEvidence
from agentweather.schemas.time import UtcTimestamp
from dashboard.services.data_service import DashboardDataService


class ModelScores(BaseModel):
    compared: int | None = None
    common_scores: dict[str, float | None] = Field(default_factory=dict)


class EvaluationWindow(BaseModel):
    models: dict[str, dict[str, ModelScores]]
    unavailable: dict = Field(default_factory=dict)


class FrozenEvaluation(BaseModel):
    city: str
    dataset: str
    run_id: str
    domain: Literal["retrospective_era5_reference"]
    promotion: Literal["blocked"]
    outputs: dict[str, dict[str, EvaluationWindow]]


class ReanalysisSeries(BaseModel):
    metric: str
    unit: str
    hours: list[UtcTimestamp]
    values: list[float | None]
    provider: Literal["open_meteo"]
    source_kind: Literal["reanalysis"]
    source_ref: Literal["era5"]


class ReanalysisArchive(BaseModel):
    schema_version: Literal[1]
    city_id: str
    dataset_version: str
    data_class: Literal["real"]
    series: dict[str, ReanalysisSeries]


class CalendarSample(BaseModel):
    feature: str
    sample_stride_hours: int
    reference: list[float]
    recent: list[float]


class ReviewEvidence(BaseModel):
    schema_version: Literal[1]
    city_id: str
    domain: Literal["retrospective_era5_reference"]
    promotion: Literal["blocked"]
    attribution: Literal["Open-Meteo ERA5 / Copernicus Climate Change Service"]
    source_link: Literal["https://open-meteo.com/en/licence"]
    monitoring: MonitoringReport
    archived_replay: ReferenceForecast | None = None
    evaluation: FrozenEvaluation | None = None
    historical_analytics: ReanalysisArchive | None = None
    calendar_feature_samples: list[CalendarSample] = Field(default_factory=list)

    @property
    def reference(self) -> ReferenceEvidence:
        assert self.monitoring.reference is not None  # Enforced by the reader.
        return self.monitoring.reference


def validate_review(raw: object, city_id: str) -> ReviewEvidence | None:
    if not isinstance(raw, Mapping):
        return None
    try:
        evidence = ReviewEvidence.model_validate(raw)
    except ValidationError:
        return None
    ref = evidence.monitoring.reference
    if evidence.city_id != city_id or evidence.monitoring.city_id != city_id or ref is None:
        return None
    replay = evidence.archived_replay
    if replay is not None and (
        replay.city_id != city_id
        or replay.dataset_version != ref.dataset_version
        or replay.run_id != ref.run_id
    ):
        return None
    archive = evidence.historical_analytics
    if archive is not None and (
        archive.city_id != city_id or archive.dataset_version != ref.dataset_version
    ):
        return None
    evaluation = evidence.evaluation
    if evaluation is not None and (
        evaluation.city != city_id
        or evaluation.dataset != ref.dataset_version
        or evaluation.run_id != ref.run_id
    ):
        return None
    return evidence


def read_review(service: DashboardDataService, city_id: str | None) -> ReviewEvidence | None:
    """Memoize immutable artifacts for the current session and backend binding."""
    reader = getattr(service, "get_review_evidence", None)
    if service.mode != "live" or city_id is None or not callable(reader):
        return None
    now = monotonic()
    binding, entries = st.session_state.get("_aw_review_v2", (None, {}))
    stored = {key: item for key, item in entries.items() if now < item[0]}
    if binding != id(service):
        stored = {}
    if city_id not in stored:
        evidence = validate_review(reader(city_id), city_id)
        if evidence is None:
            return None
        if len(stored) >= 4:
            stored.pop(next(iter(stored)))
        stored[city_id] = (now + 300, evidence)
        st.session_state["_aw_review_v2"] = (id(service), stored)
    return stored[city_id][1]
