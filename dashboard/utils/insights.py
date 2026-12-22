"""Deterministic, evidence-backed insights derived from dashboard contract objects.

Nothing here invents intelligence. Every insight is computed from fields the service
returned, plus read-only policy thresholds in ``configs/alert_rules.yaml`` and
``configs/models.yaml``. There is no composite "confidence score": reliability is shown as
separate factors, each with the evidence it was derived from. Pure functions only (no
Streamlit), so they are unit-testable and reusable once the live adapter exists.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Literal

from agentweather.schemas.weather import AqiScale, Output, SourceKind
from dashboard.services.contracts import (
    AlertView,
    CacheStatus,
    CurrentConditions,
    ForecastBundle,
    ModelMetric,
    ModelPerformance,
    OutputSeries,
)
from dashboard.utils.formatting import OUTPUT_META, compass, fmt_number, fmt_output, fmt_run_id
from dashboard.utils.timezones import fmt_local, fmt_local_time

CONFIGS = Path(__file__).resolve().parents[2] / "configs"

Tone = Literal["neutral", "accent", "success", "warning", "critical", "info", "demo"]
FactorState = Literal["good", "caution", "poor", "unknown"]

SEVERITY_RANK = {"severe": 0, "high": 1, "advisory": 2}
SEVERITY_TONE: dict[str, Tone] = {"severe": "critical", "high": "critical", "advisory": "warning"}
BASELINE_FAMILY = "seasonal_naive"

# Display heuristics (not alert policy). Named so the UI can disclose them.
TEMP_SWING_C = 8.0
RAIN_LIKELY_PCT = 50.0
WIND_SHIFT_DEG = 90.0
NO_ALERTS_LINE = "No alert records returned for this window."
APPROACH_FRACTION = 0.85


@dataclass(frozen=True)
class Insight:
    """One statement for the user, with the evidence it was derived from."""

    key: str
    tone: Tone
    icon: str
    title: str
    detail: str
    at: datetime | None = None
    evidence: tuple[str, ...] = ()
    basis: Literal["policy", "heuristic", "service"] = "service"
    rank: int = 50


@dataclass(frozen=True)
class Factor:
    """A single reliability factor. Never combined into a single score."""

    key: str
    label: str
    state: FactorState
    value: str
    evidence: str


@dataclass(frozen=True)
class AlertRule:
    rule_id: str
    output: str
    operator: str
    threshold: float
    severity: str


@dataclass(frozen=True)
class SkillRow:
    output: Output
    horizon_hours: int
    family: str
    metric: str
    value: float
    baseline: float
    skill: float  # 1 - value / baseline; positive = better than the seasonal-naive baseline.


HORIZONS = 24  # Every output is forecast hourly from +1h to +24h.


@dataclass(frozen=True)
class OutputReadiness:
    output: Output
    family: str | None
    version: str | None
    validation_status: str | None
    metric: str | None
    mean_skill: float | None
    best_horizon: int | None
    worst_horizon: int | None
    beats_baseline_share: float | None
    samples: int
    verdict: Literal["ready", "marginal", "underperforming", "unvalidated", "no_data"]
    notes: tuple[str, ...] = field(default_factory=tuple)
    horizons_won: int = 0
    horizons_evaluated: int = 0


# --------------------------------------------------------------------------- policy


def _read_yaml(name: str) -> dict:
    try:
        import yaml

        data = yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # Missing file or parser: insights degrade to service data only.
        return {}


@lru_cache(maxsize=1)
def alert_rules() -> tuple[AlertRule, ...]:
    """Alert thresholds from configs/alert_rules.yaml (read-only)."""
    rules = []
    for rule_id, spec in (_read_yaml("alert_rules.yaml").get("rules") or {}).items():
        try:
            rules.append(
                AlertRule(
                    rule_id=str(rule_id),
                    output=str(spec["output"]),
                    operator=str(spec.get("operator", "gte")),
                    threshold=float(spec["threshold"]),
                    severity=str(spec.get("severity", "advisory")),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return tuple(rules)


@lru_cache(maxsize=1)
def promotion_min_improvement() -> float:
    """Minimum relative improvement required for promotion (configs/models.yaml)."""
    try:
        return float(_read_yaml("models.yaml").get("promotion_min_relative_improvement", 0.01))
    except (TypeError, ValueError):
        return 0.01


# --------------------------------------------------------------------------- helpers


def _points(series: OutputSeries | None) -> list[tuple[datetime, float]]:
    if series is None:
        return []
    return [(pt.at, pt.value) for pt in series.forecast if pt.value is not None]


def _fmt(output: Output, value: float) -> str:
    return fmt_output(output, value)


def _label(output: Output) -> str:
    meta = OUTPUT_META.get(output)
    return meta["label"] if meta else str(output)


def circular_diff(a: float, b: float) -> float:
    """Smallest absolute angle between two bearings, in degrees."""
    d = abs(a - b) % 360
    return 360 - d if d > 180 else d


def _aqi_rule_applies(scale: AqiScale | None) -> bool:
    # The numeric AQI thresholds in alert_rules.yaml are 0-500 index values; they are not
    # meaningful on OpenWeather's 1-5 category scale.
    return scale in (AqiScale.US_EPA, AqiScale.AQICN_REPORTED)


# --------------------------------------------------------------------------- changes


def significant_changes(bundle: ForecastBundle | None, tz: str) -> list[Insight]:
    """Notable changes over the forecast window, each tied to the values that cause it.

    Policy insights compare forecast values with configs/alert_rules.yaml thresholds.
    Heuristic insights use the named display constants above and are labelled as such.
    """
    if bundle is None or not bundle.series:
        return []
    out: list[Insight] = []
    rules = alert_rules()

    for rule in rules:
        try:
            output = Output(rule.output)
        except ValueError:
            continue
        if output == Output.AQI and not _aqi_rule_applies(bundle.aqi_scale):
            continue
        pts = _points(bundle.series.get(output))
        if not pts or rule.operator not in ("gte", "gt"):
            continue
        crossing = next(((t, v) for t, v in pts if v >= rule.threshold), None)
        peak_t, peak_v = max(pts, key=lambda tv: tv[1])
        if crossing is not None:
            t, v = crossing
            out.append(
                Insight(
                    key=f"policy:{rule.rule_id}",
                    tone=SEVERITY_TONE.get(rule.severity, "warning"),
                    icon=(
                        "notification_important" if rule.severity == "advisory" else "crisis_alert"
                    ),
                    title=(
                        f"{_label(output)} reaches the {rule.rule_id.replace('_', ' ')} threshold"
                    ),
                    detail=(
                        f"Forecast {_fmt(output, v)} at {fmt_local_time(t, tz)}, peaking at "
                        f"{_fmt(output, peak_v)} at {fmt_local_time(peak_t, tz)}."
                    ),
                    at=t,
                    evidence=(
                        f"rule {rule.rule_id}: {_label(output).lower()} ≥ "
                        f"{_fmt(output, rule.threshold)} ({rule.severity})",
                        "configs/alert_rules.yaml",
                    ),
                    basis="policy",
                    rank=10 + SEVERITY_RANK.get(rule.severity, 2),
                )
            )
        elif peak_v >= APPROACH_FRACTION * rule.threshold and peak_v > 0:
            out.append(
                Insight(
                    key=f"approach:{rule.rule_id}",
                    tone="info",
                    icon="trending_up",
                    title=f"{_label(output)} approaches, but stays below, its alert threshold",
                    detail=(
                        f"Peak {_fmt(output, peak_v)} at {fmt_local_time(peak_t, tz)}; the "
                        f"{rule.rule_id.replace('_', ' ')} rule triggers at "
                        f"{_fmt(output, rule.threshold)}."
                    ),
                    at=peak_t,
                    evidence=(
                        f"display heuristic: at least {APPROACH_FRACTION:.0%} "
                        f"of the {rule.rule_id} threshold",
                        "threshold from configs/alert_rules.yaml",
                    ),
                    basis="heuristic",
                    rank=30,
                )
            )

    temps = _points(bundle.series.get(Output.TEMPERATURE))
    if temps:
        lo_t, lo_v = min(temps, key=lambda tv: tv[1])
        hi_t, hi_v = max(temps, key=lambda tv: tv[1])
        if hi_v - lo_v >= TEMP_SWING_C:
            out.append(
                Insight(
                    key="temp_swing",
                    tone="accent",
                    icon="device_thermostat",
                    title=f"{fmt_number(hi_v - lo_v, 1)}°C temperature swing in 24 hours",
                    detail=(
                        f"Low {_fmt(Output.TEMPERATURE, lo_v)} at {fmt_local_time(lo_t, tz)}, "
                        f"high {_fmt(Output.TEMPERATURE, hi_v)} at {fmt_local_time(hi_t, tz)}."
                    ),
                    at=min(lo_t, hi_t),
                    evidence=(f"display heuristic: range ≥ {TEMP_SWING_C:g}°C",),
                    basis="heuristic",
                    rank=40,
                )
            )

    rain = _points(bundle.series.get(Output.RAIN_PROBABILITY))
    if rain:
        first_v = rain[0][1]
        if first_v < RAIN_LIKELY_PCT:
            onset = next(((t, v) for t, v in rain if v >= RAIN_LIKELY_PCT), None)
            if onset is not None:
                out.append(
                    Insight(
                        key="rain_onset",
                        tone="info",
                        icon="rainy",
                        title=(
                            f"Rain becomes more likely than not from {fmt_local_time(onset[0], tz)}"
                        ),
                        detail=(
                            f"Rain probability rises from {_fmt(Output.RAIN_PROBABILITY, first_v)} "
                            f"to {_fmt(Output.RAIN_PROBABILITY, onset[1])}."
                        ),
                        at=onset[0],
                        evidence=(f"display heuristic: probability ≥ {RAIN_LIKELY_PCT:g}%",),
                        basis="heuristic",
                        rank=35,
                    )
                )
        else:
            easing = next(((t, v) for t, v in rain if v < RAIN_LIKELY_PCT), None)
            if easing is not None:
                out.append(
                    Insight(
                        key="rain_easing",
                        tone="success",
                        icon="partly_cloudy_day",
                        title=f"Rain chance eases below 50% from {fmt_local_time(easing[0], tz)}",
                        detail=(
                            f"Rain probability falls from {_fmt(Output.RAIN_PROBABILITY, first_v)} "
                            f"to {_fmt(Output.RAIN_PROBABILITY, easing[1])}."
                        ),
                        at=easing[0],
                        evidence=(f"display heuristic: probability < {RAIN_LIKELY_PCT:g}%",),
                        basis="heuristic",
                        rank=45,
                    )
                )

    precip = _points(bundle.series.get(Output.PRECIPITATION))
    if precip:
        total = sum(v for _, v in precip)
        if total >= 1.0:
            wettest_t, wettest_v = max(precip, key=lambda tv: tv[1])
            out.append(
                Insight(
                    key="precip_total",
                    tone="info",
                    icon="water_drop",
                    title=f"{fmt_number(total, 1)} mm of precipitation expected over 24 hours",
                    detail=(
                        f"Wettest hour {fmt_local_time(wettest_t, tz)} with "
                        f"{_fmt(Output.PRECIPITATION, wettest_v)}."
                    ),
                    at=wettest_t,
                    evidence=("sum of hourly forecast values",),
                    basis="service",
                    rank=46,
                )
            )

    wind_dir = _points(bundle.series.get(Output.WIND_DIRECTION))
    if len(wind_dir) >= 2:
        shift = circular_diff(wind_dir[0][1], wind_dir[-1][1])
        clockwise = (wind_dir[-1][1] - wind_dir[0][1]) % 360 < 180
        if shift >= WIND_SHIFT_DEG:
            out.append(
                Insight(
                    key="wind_shift",
                    tone="neutral",
                    icon="explore",
                    title=(
                        f"Wind {'veers' if clockwise else 'backs'} {fmt_number(shift, 0)}° "
                        f"({'clockwise' if clockwise else 'anticlockwise'}) over the window"
                    ),
                    detail=(
                        f"From {compass(wind_dir[0][1])} at {fmt_local_time(wind_dir[0][0], tz)} "
                        f"to {compass(wind_dir[-1][1])} at {fmt_local_time(wind_dir[-1][0], tz)}."
                    ),
                    at=wind_dir[-1][0],
                    evidence=(f"display heuristic: circular change ≥ {WIND_SHIFT_DEG:g}°",),
                    basis="heuristic",
                    rank=48,
                )
            )

    return sorted(out, key=lambda i: (i.rank, i.at or datetime.max.replace(tzinfo=None)))


# --------------------------------------------------------------------------- risks


def ranked_alerts(alerts: Iterable[AlertView], now: datetime) -> list[tuple[AlertView, str]]:
    """Active and upcoming alerts ranked by severity, then by start time.

    Returns ``(alert, state)`` pairs with state ``active`` or ``upcoming``; expired alerts are
    dropped. Windows are half-open: ``valid_from <= now < valid_until`` is active.
    """
    ranked: list[tuple[AlertView, str]] = []
    for a in alerts:
        if a.valid_until <= now:
            continue
        ranked.append((a, "active" if a.valid_from <= now else "upcoming"))
    return sorted(
        ranked,
        key=lambda pair: (
            0 if pair[1] == "active" else 1,
            SEVERITY_RANK.get(str(pair[0].severity), 3),
            pair[0].valid_from,
        ),
    )


def merge_audiences(
    ranked: Iterable[tuple[AlertView, str]],
) -> list[tuple[AlertView, str, tuple[str, ...]]]:
    """Combine findings that differ only by audience, keeping rank order and every audience."""
    merged: dict[tuple, tuple[AlertView, str, list[str]]] = {}
    for a, state in ranked:
        same = (a.rule_id, a.category, a.severity, a.title, a.message, a.valid_from, a.valid_until)
        entry = merged.setdefault(same, (a, state, []))
        if a.audience not in entry[2]:
            entry[2].append(a.audience)
    return [(a, state, tuple(audiences)) for a, state, audiences in merged.values()]


# --------------------------------------------------------------------------- reliability


def freshness_factor(status: CacheStatus | None, now: datetime) -> Factor:
    if status is None:
        return Factor(
            "freshness",
            "Data freshness",
            "unknown",
            "Not reported",
            "The service returned no cache status for this city.",
        )
    state = status.state
    mapping: dict[str, FactorState] = {
        "fresh": "good",
        "cached": "good",
        "refresh_in_progress": "caution",
        "refresh_required": "caution",
        "stale": "caution",
        "expired": "poor",
        "unavailable": "poor",
        "model_not_initialized": "unknown",
    }
    age = ""
    if status.last_updated_at is not None:
        minutes = max(0, int((now - status.last_updated_at).total_seconds() // 60))
        age = f"updated {minutes} min before the snapshot"
    until = ""
    if status.fresh_until is not None:
        until = f"; fresh until {status.fresh_until:%H:%M} UTC"
    return Factor(
        "freshness",
        "Data freshness",
        mapping.get(state, "unknown"),
        state.replace("_", " "),
        (age or "update time not reported") + until,
    )


def origin_factor(bundle: ForecastBundle | None) -> Factor:
    if bundle is None:
        return Factor(
            "origin", "Forecast source", "unknown", "None", "No forecast bundle was returned."
        )
    labels = {
        "agentweather_ml": ("good", "AgentWeather model"),
        "provider_forecast": ("caution", "Provider forecast"),
        "observation": ("caution", "Observation only"),
        "demo": ("unknown", "Demonstration fixture"),
        "unavailable": ("poor", "Unavailable"),
    }
    state, value = labels.get(bundle.origin, ("unknown", bundle.origin))
    evidence = f"provider {bundle.provider}"
    if bundle.run_id:
        evidence += f", run {fmt_run_id(bundle.run_id)}"
    if bundle.origin == "provider_forecast":
        evidence += "; not produced or validated by AgentWeather models"
    if bundle.origin == "demo":
        evidence += "; illustrates the layout only"
    return Factor("origin", "Forecast source", state, value, evidence)  # type: ignore[arg-type]


def uncertainty_factor(bundle: ForecastBundle | None) -> Factor:
    if bundle is None or not bundle.series:
        return Factor("uncertainty", "Uncertainty", "unknown", "Not reported", "No series.")
    with_bands = [o for o, s in bundle.series.items() if s.has_uncertainty]
    if not with_bands:
        return Factor(
            "uncertainty",
            "Uncertainty",
            "unknown",
            "No intervals supplied",
            "The forecast carries point values only; no interval is drawn or implied.",
        )
    temp = bundle.series.get(Output.TEMPERATURE)
    growth = ""
    if temp is not None and temp.has_uncertainty:
        widths = [
            (pt.upper - pt.lower)
            for pt in temp.forecast
            if pt.upper is not None and pt.lower is not None
        ]
        if len(widths) >= 2:
            growth = (
                f"; temperature interval widens from ±{fmt_number(widths[0] / 2, 1)}°C at +1h "
                f"to ±{fmt_number(widths[-1] / 2, 1)}°C at +{len(widths)}h"
            )
    return Factor(
        "uncertainty",
        "Uncertainty",
        "good" if len(with_bands) == len(bundle.series) else "caution",
        f"Intervals for {len(with_bands)} of {len(bundle.series)} outputs",
        f"intervals supplied for {', '.join(_label(o) for o in with_bands)}{growth}",
    )


def model_factor(perf: ModelPerformance | None, output: Output = Output.TEMPERATURE) -> Factor:
    readiness = output_readiness(perf, output) if perf is not None else None
    if readiness is None or readiness.verdict == "no_data":
        return Factor(
            "model",
            "Model evidence",
            "unknown",
            "No validation metrics",
            "No operational validation samples are available for this city.",
        )
    state: FactorState = {
        "ready": "good",
        "marginal": "caution",
        "underperforming": "poor",
        "unvalidated": "caution",
    }.get(readiness.verdict, "unknown")  # type: ignore[assignment]
    skill = (
        f"{readiness.mean_skill:+.0%} vs seasonal-naive {readiness.metric}"
        if readiness.mean_skill is not None
        else "no baseline comparison"
    )
    return Factor(
        "model",
        f"Model evidence ({_label(output).lower()})",
        state,
        readiness.verdict.replace("_", " "),
        f"{readiness.family or 'unknown'} {readiness.version or ''}: {skill}; "
        f"{readiness.samples} validation samples".replace("  ", " "),
    )


def reliability_factors(
    bundle: ForecastBundle | None,
    primary: CacheStatus | None,
    now: datetime,
    perf: ModelPerformance | None = None,
) -> list[Factor]:
    freshness = freshness_factor(primary, now)
    if (
        bundle is not None
        and bundle.origin == "provider_forecast"
        and primary is not None
        and primary.state == "model_not_initialized"
    ):
        # That status describes the AgentWeather model, not the provider values on screen.
        freshness = Factor(
            "freshness",
            "Data freshness",
            "unknown",
            "Not reported",
            "No update time is available for the provider forecast.",
        )
    factors = [origin_factor(bundle), freshness, uncertainty_factor(bundle)]
    if perf is not None:
        factors.append(model_factor(perf))
    return factors


# --------------------------------------------------------------------------- source credibility

SOURCE_KIND_META: dict[str, tuple[str, str]] = {
    SourceKind.STATION_MEASUREMENT: ("Station measurement", "Direct instrument reading"),
    SourceKind.MODEL_ESTIMATE: ("Modeled estimate", "Provider model, not a direct measurement"),
    SourceKind.HISTORICAL_OBSERVATION: ("Historical observation", "Archived observation"),
    SourceKind.REANALYSIS: ("Reanalysis", "Gridded reconstruction of past conditions"),
    SourceKind.EXTERNAL_FORECAST: ("External forecast", "Third-party forecast, not validated here"),
}


def source_kind_label(kind: SourceKind | str | None) -> tuple[str, str]:
    if kind is None:
        return ("Source type not reported", "The service did not classify this source.")
    return SOURCE_KIND_META.get(str(kind), (str(kind).replace("_", " ").capitalize(), ""))


# --------------------------------------------------------------------------- models


def _metric_value(m: ModelMetric) -> tuple[str, float | None]:
    if m.output == Output.RAIN_PROBABILITY and m.brier is not None:
        return "Brier", m.brier
    if m.output == Output.WIND_DIRECTION and m.circular_mae_deg is not None:
        return "circular MAE", m.circular_mae_deg
    if m.rmse is not None:
        return "RMSE", m.rmse
    return "MAE", m.mae


def _current_metrics(perf: ModelPerformance, output: Output) -> list[ModelMetric]:
    """Metrics for one output, keeping only the version in use for each registered family.

    Several versions of a family can be evaluated. Mixing them would label one version with
    another version's skill, so the champion wins, then the challenger. Families without a
    matching registered version (the baseline) are kept as returned.
    """
    order = {"champion": 0, "challenger": 1}
    metrics = [m for m in perf.metrics if m.output == output]
    evaluated = {(m.model_family, m.model_version) for m in metrics}
    current: dict[str, str] = {}
    for v in sorted(perf.versions, key=lambda v: order.get(v.role, 2)):
        if v.output == output and (
            v.role == "champion" or (v.model_family, v.model_version) in evaluated
        ):
            current.setdefault(v.model_family, v.model_version)
    return [m for m in metrics if current.get(m.model_family, m.model_version) == m.model_version]


def skill_table(perf: ModelPerformance | None, output: Output) -> list[SkillRow]:
    """Per-horizon skill of every non-baseline family vs the seasonal-naive baseline.

    skill = 1 - error / baseline_error. Lower-is-better metrics only (RMSE, MAE, Brier,
    circular MAE), so positive skill means the model beats the baseline.
    """
    if perf is None:
        return []
    by_family: dict[str, dict[int, ModelMetric]] = {}
    for m in _current_metrics(perf, output):
        if m.output == output:
            by_family.setdefault(m.model_family, {})[m.horizon_hours] = m
    base = by_family.get(BASELINE_FAMILY, {})
    rows: list[SkillRow] = []
    for family, horizons in by_family.items():
        if family == BASELINE_FAMILY:
            continue
        for h, m in sorted(horizons.items()):
            b = base.get(h)
            if b is None:
                continue
            name, value = _metric_value(m)
            bname, bvalue = _metric_value(b)
            if value is None or bvalue is None or name != bname or bvalue <= 0:
                continue
            rows.append(SkillRow(output, h, family, name, value, bvalue, 1 - value / bvalue))
    return rows


def output_readiness(perf: ModelPerformance | None, output: Output) -> OutputReadiness:
    """Readiness verdict for one output's champion, from metrics and validation status."""
    empty = OutputReadiness(output, None, None, None, None, None, None, None, None, 0, "no_data")
    if perf is None or perf.availability.state not in ("available", "partial"):
        return empty
    champion = next((v for v in perf.versions if v.output == output and v.role == "champion"), None)
    family = champion.model_family if champion else None
    rows = [r for r in skill_table(perf, output) if family is None or r.family == family]
    if family is None and rows:
        family = rows[0].family
        rows = [r for r in rows if r.family == family]
    samples = sum(m.n_samples for m in _current_metrics(perf, output) if m.model_family == family)
    if not rows:
        # A champion that passed validation but has no metrics here lacks evidence, not validation.
        unvalidated = champion is not None and champion.validation_status != "passed"
        verdict = "unvalidated" if unvalidated else "no_data"
        return OutputReadiness(
            output,
            family,
            champion.model_version if champion else None,
            champion.validation_status if champion else None,
            None,
            None,
            None,
            None,
            None,
            samples,
            verdict,  # type: ignore[arg-type]
            ("no metrics returned for the champion version",) if champion else (),
        )
    mean_skill = sum(r.skill for r in rows) / len(rows)
    best = max(rows, key=lambda r: r.skill)
    worst = min(rows, key=lambda r: r.skill)
    beats = sum(r.skill > 0 for r in rows) / len(rows)
    threshold = promotion_min_improvement()
    notes: list[str] = []
    wins = sum(r.skill > 0 for r in rows)
    validated = champion is None or champion.validation_status == "passed"
    if champion and not validated:
        notes.append(f"champion validation status is {champion.validation_status}")
    # Poor skill outranks missing validation, so a pending status can never hide it.
    if mean_skill < 0:
        verdict = "underperforming"
        notes.insert(0, "on average worse than the seasonal-naive baseline")
    elif not validated:
        verdict = "unvalidated"
    elif mean_skill < threshold:
        verdict = "marginal"
        notes.append(f"mean improvement below the {threshold:.0%} promotion threshold")
    elif beats < 0.75:
        verdict = "marginal"
        notes.append(f"beats the baseline at only {wins} of {len(rows)} horizons")
    elif len(rows) < HORIZONS:
        verdict = "marginal"
    else:
        verdict = "ready"
    if len(rows) < HORIZONS:
        notes.append(f"only {len(rows)} of {HORIZONS} horizons evaluated")
    if worst.skill < 0:
        notes.append(f"worse than baseline at +{worst.horizon_hours}h")
    return OutputReadiness(
        output=output,
        family=family,
        version=champion.model_version if champion else None,
        validation_status=champion.validation_status if champion else None,
        metric=rows[0].metric,
        mean_skill=mean_skill,
        best_horizon=best.horizon_hours,
        worst_horizon=worst.horizon_hours,
        beats_baseline_share=beats,
        samples=samples,
        verdict=verdict,  # type: ignore[arg-type]
        notes=tuple(notes),
        horizons_won=wins,
        horizons_evaluated=len(rows),
    )


def error_distribution(
    perf: ModelPerformance | None, output: Output, family: str | None = None
) -> list[float]:
    """Signed residuals (predicted - actual) from matured prediction samples."""
    if perf is None:
        return []
    return [
        s.predicted - s.actual
        for s in perf.predictions
        if s.output == output and (family is None or s.model_family == family)
    ]


def summarize_errors(residuals: Sequence[float]) -> dict[str, float] | None:
    if not residuals:
        return None
    n = len(residuals)
    mean = sum(residuals) / n
    mae = sum(abs(r) for r in residuals) / n
    rmse = math.sqrt(sum(r * r for r in residuals) / n)
    ordered = sorted(abs(r) for r in residuals)
    p90 = ordered[min(n - 1, int(math.ceil(0.9 * n)) - 1)]
    return {"n": float(n), "bias": mean, "mae": mae, "rmse": rmse, "p90_abs": p90}


# --------------------------------------------------------------------------- summary


def executive_summary(
    city_name: str,
    current: CurrentConditions | None,
    bundle: ForecastBundle | None,
    alerts: Sequence[AlertView],
    now: datetime,
    tz: str,
) -> list[str]:
    """Short deterministic sentences assembled only from returned values.

    This is not LLM output and contains no judgement beyond the named thresholds.
    """
    lines: list[str] = []
    if current is not None and current.temperature_c is not None:
        cond = (current.condition or "Conditions").capitalize()
        lines.append(
            f"{cond} in {city_name} at {_fmt(Output.TEMPERATURE, current.temperature_c)}"
            + (
                f", feeling like {_fmt(Output.TEMPERATURE, current.feels_like_c)}"
                if current.feels_like_c is not None
                else ""
            )
            + "."
        )
    if bundle is not None:
        temps = _points(bundle.series.get(Output.TEMPERATURE))
        if temps:
            lo = min(v for _, v in temps)
            hi = max(v for _, v in temps)
            lines.append(
                f"Next 24 hours: {_fmt(Output.TEMPERATURE, lo)} to {_fmt(Output.TEMPERATURE, hi)}."
            )
        rain = _points(bundle.series.get(Output.RAIN_PROBABILITY))
        if rain:
            t, v = max(rain, key=lambda tv: tv[1])
            lines.append(
                f"Highest rain chance {_fmt(Output.RAIN_PROBABILITY, v)} at "
                f"{fmt_local_time(t, tz)}."
            )
    active = [a for a, s in ranked_alerts(alerts, now) if s == "active"]
    upcoming = [a for a, s in ranked_alerts(alerts, now) if s == "upcoming"]
    if active or upcoming:
        parts = []
        if active:
            parts.append(f"{len(active)} active")
        if upcoming:
            parts.append(f"{len(upcoming)} upcoming")
        total = len(active) + len(upcoming)
        lines.append(f"{' and '.join(parts).capitalize()} alert{'s' if total > 1 else ''}.")
    else:
        lines.append(NO_ALERTS_LINE)
    return lines


def window_label(start: datetime | None, end: datetime | None, tz: str) -> str:
    if start is None or end is None:
        return "—"
    if end - start <= timedelta(days=1):
        return f"{fmt_local(start, tz, '%a %H:%M')} → {fmt_local(end, tz, '%a %H:%M')}"
    return f"{fmt_local(start, tz, '%d %b %H:%M')} → {fmt_local(end, tz, '%d %b %H:%M')}"
