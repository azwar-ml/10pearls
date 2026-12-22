"""Private historical charts kept separate from live weather and operational status."""

from __future__ import annotations

import math
from collections import Counter
from datetime import UTC, timedelta
from time import monotonic

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.intelligence import callout
from dashboard.components.layout import html, section
from dashboard.components.navigation import ViewContext
from dashboard.components.status_panel import origin_badge
from dashboard.services.contracts import Availability, Output
from dashboard.services.review_evidence import ModelScores, ReviewEvidence, read_review
from dashboard.theme.plotly_theme import PLOTLY_CONFIG, apply_theme
from dashboard.utils.formatting import MISSING, OUTPUT_META, md, md_escape, safe
from dashboard.utils.timezones import fmt_local, local_hover, zone

REFERENCE_OUTPUTS = tuple(o for o in Output if o not in {Output.AQI, Output.UV})


LABELS = {
    "cloud_pct": "Cloud cover",
    "pressure_hpa": "Surface pressure",
    "hour_sin": "Hour of day (sine)",
    "hour_cos": "Hour of day (cosine)",
    "hour_harmonic_sin": "Half-day cycle (sine)",
    "hour_harmonic_cos": "Half-day cycle (cosine)",
    "year_sin": "Time of year (sine)",
    "year_cos": "Time of year (cosine)",
    "seasonal_naive": "Seasonal baseline",
    "sarimax": "SARIMAX",
    "random_forest": "Random Forest",
    "lstm": "PyTorch LSTM",
    "rmse": "RMSE",
    "mae": "MAE",
    "r2": "R²",
    "brier": "Brier score",
    "circular_mae_degrees": "Circular error (°)",
}
UNITS = {
    "percent": "%",
    "mm/hour": "mm/h",
    "hpa": "hPa",
    "celsius": "°C",
    "degrees": "°",
}
BASELINE = "seasonal_naive"
ERROR_METRICS = ("rmse", "brier", "circular_mae_degrees")
UNSUPPORTED_TEXT = {
    "unsupported_model_or_output_transform": "No explanation is available for this output. The "
    "archived method does not support its model or output transform.",
    "ml_target_disabled": "No explanation is available: AgentWeather does not predict this output.",
}
# The adapter's operational text for a city without archived evidence points at a private view
# that this page already tried. Any other backend reason is shown unchanged.
_ADAPTER_REVIEW_TEXT = "Retrospective evidence requires the dashboard's private review view."


def _label(value: Output | str) -> str:
    known = LABELS.get(value) or OUTPUT_META.get(value, {}).get("label")
    return known or value.replace("_", " ").capitalize()


NO_REVIEW_EVIDENCE = (
    "No operational source is connected, and no archived review evidence is available "
    "for this city."
)


def without_review(availability: Availability, reason: str = NO_REVIEW_EVIDENCE) -> Availability:
    """State for a page whose operational source and archived evidence are both missing."""
    if availability.reason != _ADAPTER_REVIEW_TEXT:
        return availability
    return availability.model_copy(update={"reason": reason})


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def baseline_takeaway(scores: dict[str, ModelScores]) -> tuple[str, bool] | None:
    """Plain comparison with the seasonal baseline, and whether any model is behind it."""
    base = scores.get(BASELINE)
    metric = next((m for m in ERROR_METRICS if base and m in base.common_scores), None)
    if base is None or metric is None or not _finite(base.common_scores[metric]):
        return None
    reference = base.common_scores[metric]
    better, worse, level, below_mean, unmatched = [], [], [], [], []
    for model, item in scores.items():
        value = item.common_scores.get(metric)
        if model == BASELINE or not _finite(value):
            continue
        if item.compared != base.compared:
            unmatched.append(_label(model))
            continue
        group = better if value < reference else worse if value > reference else level
        group.append(_label(model))
        r2 = item.common_scores.get("r2")
        if r2 is not None and r2 < 0:
            below_mean.append(_label(model))
    if unmatched and not (better or worse or level):
        return "No model was scored on the same pairs as the baseline, so none is compared.", True
    if not (better or worse or level):
        return "No fitted model has comparable scores in this window, only the baseline.", True
    name = _label(metric).split(" (")[0]
    parts = [
        f"{name} against the seasonal baseline: "
        + "; ".join(
            f"{word} for {', '.join(names)}"
            for word, names in (("lower", better), ("higher", worse), ("equal", level))
            if names
        )
        + ". Lower is better."
    ]
    if below_mean:
        parts.append(
            f"R² is below zero for {', '.join(below_mean)}: a larger squared error than "
            "always predicting this window's average."
        )
    if unmatched:
        parts.append(f"Scored on different pairs, so not compared: {', '.join(unmatched)}.")
    parts.append("Results differ between windows, so compare them before drawing conclusions.")
    return " ".join(parts), bool(worse)


def sample_shares(values: list[float]) -> dict[str, float]:
    """Share of samples at each distinct value (3 decimals)."""
    counts = Counter(f"{round(v, 3) + 0.0:.3f}" for v in values)  # + 0.0 turns -0.0 into 0.0
    return {key: count / len(values) for key, count in counts.items()} if values else {}


def _provenance(ctx: ViewContext, evidence: ReviewEvidence) -> None:
    html(origin_badge(ctx.palette, "retrospective_reference"))
    st.caption(
        f"Private review · {md(evidence.attribution)} · "
        f"Dataset {md_escape(evidence.reference.dataset_version)} "
        f"· Run {md_escape(evidence.reference.run_id)} · Production promotion blocked. "
        f"[Source and licence]({evidence.source_link})"
    )


def _chart(
    ctx: ViewContext,
    fig: go.Figure,
    key: str,
    *,
    legend: bool = False,
    x_title: str = "",
    y_title: str = "",
) -> None:
    apply_theme(fig, ctx.palette, legend=legend)
    if x_title:
        fig.update_xaxes(title_text=x_title)
    if y_title:
        fig.update_yaxes(title_text=y_title)
    st.plotly_chart(
        fig,
        config=PLOTLY_CONFIG,
        theme=None,
        key=key,
        width="stretch",
    )


MAX_STATIC_ROWS = 30


def _cell(value: object) -> tuple[str, bool]:
    """Escaped cell text and whether it is numeric."""
    if value is None or value != value:  # None or NaN
        return MISSING, False
    if isinstance(value, bool) or not isinstance(value, int | float):
        return safe(str(value), 300), False
    return (f"{value:,}" if isinstance(value, int) else f"{value:.4g}"), True


def _table(rows: list[dict], label: str = "Archived evidence") -> None:
    """Semantic table for short results; the interactive grid only for long ones."""
    if len(rows) > MAX_STATIC_ROWS or not rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    cells = [[_cell(row.get(column)) for column in columns] for row in rows]
    numeric = [any(line[i][1] for line in cells) for i in range(len(columns))]
    css = [' class="num"' if flag else "" for flag in numeric]
    head = "".join(
        f'<th scope="col"{cls}>{safe(str(name), 80)}</th>'
        for name, cls in zip(columns, css, strict=True)
    )
    body = "".join(
        f'<tr><th scope="row">{line[0][0]}</th>'
        + "".join(f"<td{cls}>{text}</td>" for (text, _), cls in zip(line[1:], css[1:], strict=True))
        + "</tr>"
        for line in cells
    )
    fit = " aw-table-fit" if len(columns) <= 5 else ""
    html(
        f'<div class="aw-table-wrap{fit}" tabindex="0" role="region" aria-label="{safe(label)}">'
        f'<table class="aw-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    )


def render_evaluation(ctx: ViewContext) -> bool:
    evidence = read_review(ctx.service, ctx.city_id)
    if evidence is None or not evidence.evaluation:
        return False
    evaluation = evidence.evaluation.outputs
    outputs = [o for o in REFERENCE_OUTPUTS if evaluation.get(o)]
    if not outputs:
        return False
    section("Historical model evaluation", "Frozen comparisons on matched ERA5 reference labels")
    _provenance(ctx, evidence)
    st.caption(
        "Numerical AQI and UV prediction are disabled. Wind direction uses circular error "
        "with calm observed winds excluded. These comparisons do not establish operational skill."
    )
    left, center, right = st.columns(3)
    output = left.selectbox("Evaluated output", outputs, format_func=_label)
    splits = evaluation[output]
    split = center.selectbox("Evaluation window", list(splits), format_func=_label)
    horizon = right.selectbox(
        "Horizon",
        ["all", *map(str, range(1, 25))],
        format_func=lambda h: "All horizons" if h == "all" else f"+{h}h",
    )
    result = splits[split]
    rows = []
    selected = {
        m: horizons[horizon] for m, horizons in result.models.items() if horizon in horizons
    }
    for model in result.models:
        scores = selected.get(model)
        rows.append(
            {
                "Model": _label(model),
                "Matched pairs": scores.compared if scores else None,
                **({_label(k): v for k, v in scores.common_scores.items()} if scores else {}),
            }
        )
    if rows:
        _table(rows, "Archived model comparison")
        takeaway = baseline_takeaway(selected)
        if takeaway:
            text, behind = takeaway
            callout(
                ctx.palette,
                text,
                tone="warning" if behind else "info",
                icon_name="balance",
                title="What this means",
            )
    else:
        st.info("This target and window have no comparable model scores.")
    if result.unavailable:
        with st.expander("Unavailable comparisons"):
            _table(
                [
                    {"Model": _label(str(k)), "Reason": str(v).replace("_", " ").capitalize()}
                    for k, v in result.unavailable.items()
                ],
                "Models not compared",
            )
    st.caption(
        "Table uses the original frozen evaluation. The Phase 04 final audit also compares "
        "latest-released persistence and reports calibration and precision–recall. "
        "Local review files: artifacts/phase04/final-audit-v1/evaluation.csv and "
        "rain_diagnostics.json."
    )
    if output == Output.RAIN_PROBABILITY:
        st.warning(
            "The audited +24h test slice included 14 wet events across 1,290 cases in two spells. "
            "At a threshold of 0.5 the fitted models detected none of them. Use these scores "
            "for retrospective research only."
        )
    return True


def render_history(ctx: ViewContext) -> bool:
    evidence = read_review(ctx.service, ctx.city_id)
    if evidence is None or not evidence.historical_analytics:
        return False
    archive = evidence.historical_analytics
    series = {
        item.metric: item
        for item in archive.series.values()
        if item.hours
        and len(item.hours) == len(item.values)
        and item.metric not in {"aqi", "uv_index"}
    }
    if not series:
        return False
    section("ERA5 reanalysis history", "Hourly reference data for research")
    _provenance(ctx, evidence)
    st.caption(
        "ERA5 is reanalysis. Local station observations and numerical AQI and UV are absent."
    )
    left, right = st.columns([1, 2])
    fields = sorted(series, key=lambda name: (name != Output.TEMPERATURE, _label(name)))
    field = left.selectbox("Historical metric", fields, format_func=_label)
    item = series[field]
    frame = pd.DataFrame(
        {"Valid time (UTC)": pd.to_datetime(item.hours, utc=True), "Value": item.values}
    )
    local = frame["Valid time (UTC)"].dt.tz_convert(zone(ctx.tz))
    earliest, latest = local.min().date(), local.max().date()
    dates = right.date_input(
        "Local date range",
        value=(max(earliest, latest - timedelta(days=6)), latest),
        min_value=earliest,
        max_value=latest,
        key=f"review_dates_{ctx.city_id}",
    )
    if len(dates) != 2:
        st.info("Choose a start and end date.")
        return True
    selected = frame.loc[(local.dt.date >= dates[0]) & (local.dt.date <= dates[1])]
    if selected.empty:
        st.info("No reference hours are available in this range.")
        return True
    st.caption(
        f"{selected['Value'].count():,} values across {len(selected):,} reference hours · "
        f"Plot axis in UTC, hover in {md(ctx.tz)}."
    )
    fig = go.Figure(
        go.Scatter(
            x=selected["Valid time (UTC)"],
            y=selected["Value"],
            customdata=local_hover(selected["Valid time (UTC)"].tolist(), ctx.tz),
            mode="markers" if field == Output.WIND_DIRECTION else "lines",
            connectgaps=False,
            hovertemplate="%{customdata} · %{y:.2f}<extra></extra>",
        )
    )
    _chart(
        ctx,
        fig,
        "review_history",
        x_title="Valid time (UTC)",
        y_title=UNITS.get(item.unit, item.unit),
    )
    with st.expander("Accessible data table"):
        _table(
            selected.assign(**{"Local valid time": local.loc[selected.index].astype(str)}).to_dict(
                "records"
            ),
            "Historical values",
        )
    with st.expander("Reference label coverage"):
        st.caption("Counts describe the monitoring windows and are independent of the date filter.")
        _table(
            [
                {
                    "Output": _label(output),
                    "Expected hours": coverage.expected_hours,
                    "Released": coverage.released_hours,
                    "Pending": coverage.pending_hours,
                    "Missing": coverage.missing_hours,
                    "Status": coverage.status,
                }
                for output, coverage in evidence.reference.coverage.items()
            ],
            "Reference label coverage",
        )
    return True


def render_explanation(ctx: ViewContext, output: Output) -> bool:
    evidence = read_review(ctx.service, ctx.city_id)
    if evidence is None:
        return False
    explanation = evidence.reference.explanations.get(output)
    if explanation is None:
        return False
    section("Random Forest explanation", "TreeSHAP on the archived ERA5 model output")
    _provenance(ctx, evidence)
    if explanation.status == "unsupported":
        st.info(UNSUPPORTED_TEXT.get(explanation.reason, md(explanation.reason)))
        return True
    fraction = explanation.scale == "raw_probability_fraction"
    scale = "probability (0 to 1)" if fraction else OUTPUT_META[output]["unit"]
    suffix = " (probability, 0 to 1)" if fraction else f" {scale}"
    st.caption(
        f"Average absolute effect of each input over {explanation.count} explained hours, in "
        f"{scale}. "
        "Contributions describe the model before serving bounds and do not establish causation."
    )
    means = sorted(explanation.sample_mean_absolute.items(), key=lambda pair: pair[1])
    summary = go.Figure(
        go.Bar(
            x=[v for _, v in means],
            y=[_label(k) for k, _ in means],
            orientation="h",
            hovertemplate="%{y}: %{x:.4g}<extra></extra>",
        )
    )
    _chart(
        ctx,
        summary,
        "review_shap_sample",
        x_title=f"Mean absolute SHAP, {scale}",
        y_title="Input",
    )
    points = {p.valid_at: p for p in explanation.points}
    at = st.selectbox(
        "Archived valid time", list(points), format_func=lambda t: fmt_local(t, ctx.tz)
    )
    point = points[at]
    st.caption(
        f"Average prediction {explanation.expected_value:.4g}{suffix} · This hour's raw "
        f"prediction {point.raw_prediction:.4g}{suffix}. The contributions add up to the "
        "difference."
    )
    _table(
        [
            {"Input": _label(key), f"Contribution ({scale})": value}
            for key, value in sorted(
                point.contributions.items(), key=lambda pair: abs(pair[1]), reverse=True
            )
        ],
        "Input contributions",
    )
    return True


def render_drift(ctx: ViewContext) -> None:
    evidence = read_review(ctx.service, ctx.city_id)
    if evidence is None:
        return
    ref = evidence.reference
    section("Historical drift diagnostics", "Frozen Lahore Random Forest and calendar inputs")
    _provenance(ctx, evidence)
    st.caption(
        f"Reference starts {fmt_local(ref.windows.start, ctx.tz)} · Recent starts "
        f"{fmt_local(ref.windows.recent_start, ctx.tz)} · Ends "
        f"{fmt_local(ref.windows.end, ctx.tz)} · As of "
        f"{fmt_local(ref.windows.evaluated_as_of, ctx.tz)}. Retraining is ineligible."
    )
    _table(
        [
            {
                "Output": _label(check.output),
                "Horizon (h)": check.horizon_hours,
                "Metric": _label(check.primary_metric),
                "Reference": check.reference.metrics.get(check.primary_metric),
                "Recent": check.recent.metrics.get(check.primary_metric),
                "Paired (reference)": check.reference.paired,
                "Paired (recent)": check.recent.paired,
                "Verdict": check.status.replace("_", " ").capitalize(),
                "Wet hours (reference / recent)": MISSING
                if check.reference.wet_events is None
                else f"{check.reference.wet_events} / {check.recent.wet_events}",
            }
            for check in ref.performance
        ],
        "Output drift checks",
    )
    st.markdown("**Calendar inputs**")
    _table(
        [
            {
                "Input": _label(feature.feature),
                "KS distance": feature.ks_distance,
                "Threshold": feature.threshold,
                "Reference hours": feature.reference_count,
                "Recent hours": feature.recent_count,
                "Verdict": feature.status.replace("_", " ").capitalize(),
            }
            for feature in ref.feature_drift
        ],
        "Calendar input drift checks",
    )
    samples = {row.feature: row for row in evidence.calendar_feature_samples}
    if samples:
        st.caption(
            "Time-of-year inputs always move between consecutive calendar windows, so their drift "
            "verdict reflects the date, not a data problem."
        )
        name = st.selectbox("Calendar feature sample", list(samples), format_func=_label)
        sample = samples[name]
        figure = go.Figure()
        shares = {key: sample_shares(getattr(sample, key)) for key in ("reference", "recent")}
        distinct = sorted({float(v) for part in shares.values() for v in part})
        discrete = len(distinct) <= 8
        lo, hi = (distinct[0], distinct[-1]) if distinct else (0.0, 1.0)
        for key in ("reference", "recent"):
            if discrete:  # Six-hour samples hit only a few clock values: compare each one.
                figure.add_bar(
                    name=key.title(),
                    x=[f"{v:.3f}" for v in distinct],
                    y=[shares[key].get(f"{v:.3f}", 0) for v in distinct],
                )
            else:
                figure.add_histogram(
                    name=key.title(),
                    x=getattr(sample, key),
                    histnorm="probability",
                    xbins={"start": lo, "end": hi + (hi - lo) / 24, "size": (hi - lo) / 24},
                    opacity=0.75,
                )
        figure.update_layout(barmode="group" if discrete else "overlay")
        if discrete:
            figure.update_xaxes(type="category")
        _chart(
            ctx,
            figure,
            "review_drift_sample",
            legend=True,
            x_title="Encoded value",
            y_title="Share of samples",
        )
        st.caption(
            f"Display samples use a {sample.sample_stride_hours}h stride. "
            "KS distances above use the full reference windows."
        )


def render_replay(ctx: ViewContext) -> None:
    evidence = read_review(ctx.service, ctx.city_id)
    if evidence is None or evidence.archived_replay is None:
        return
    archive = evidence.archived_replay
    with st.expander("Experimental ERA5 forecast replay"):
        _provenance(ctx, evidence)
        st.caption(
            f"Historical forecast origin {fmt_local(archive.origin, ctx.tz)}. This replay "
            "does not contribute to current weather, screening, or rain guidance."
        )
        runner = getattr(ctx.service, "replay", None)
        if callable(runner):
            key = (
                f"_aw_replay_{ctx.service.mode}_{ctx.city_id}_{archive.dataset_version}_"
                f"{archive.run_id}_{archive.family}_{archive.origin.isoformat()}"
            )
            previous = st.session_state.get(key)
            cooldown_key = f"{key}_attempt"
            attempted = st.session_state.get(cooldown_key)
            if st.button(
                "Run historical forecast agent", key="review_run", disabled=previous is not None
            ):
                if attempted is not None and monotonic() - attempted < 30:
                    st.info("Wait 30 seconds after the last attempt before retrying.")
                else:
                    st.session_state[cooldown_key] = monotonic()
                    with st.spinner("Executing the private forecast agent…"):
                        try:
                            response = runner(ctx.city_id, archive.origin, family=archive.family)
                        except (ImportError, OSError, RuntimeError):
                            response = None
                    result = getattr(response, "reference_forecast", None)
                    if (
                        getattr(response, "status", None) == "experimental"
                        and result is not None
                        and result.city_id == ctx.city_id
                        and result.run_id == archive.run_id
                        and result.origin == archive.origin
                        and result.dataset_version == archive.dataset_version
                        and result.family == archive.family
                    ):
                        st.session_state[key] = result
                        st.rerun()
                    else:
                        st.warning("Execution is unavailable. The frozen archive is still visible.")
            if previous is not None:
                archive = previous
                st.success("Historical forecast execution completed in this session.")
        output = st.selectbox("Archived forecast output", REFERENCE_OUTPUTS, format_func=_label)
        values = [getattr(p, output) for p in archive.points]
        if not any(value is not None for value in values):
            st.info("This run has no values for the selected output.")
            return
        times = [p.valid_at for p in archive.points]
        lead = [p.horizon_hours for p in archive.points]
        local = local_hover(times, ctx.tz)
        unit = OUTPUT_META[output]["unit"]
        figure = go.Figure(
            go.Scatter(
                x=lead,
                y=values,
                customdata=local,
                mode="markers" if output == Output.WIND_DIRECTION else "lines+markers",
                connectgaps=False,
                hovertemplate="%{customdata} · %{y:.2f}<extra></extra>",
            )
        )
        _chart(ctx, figure, "review_forecast", x_title="Hours after archived origin", y_title=unit)
        st.caption(f"Artifact generated {archive.generated_at.astimezone(UTC):%Y-%m-%d %H:%M UTC}.")
        with st.expander("Forecast values"):
            _table(
                [
                    {"Lead (h)": h, "Valid time": t, f"Value ({unit})": v}
                    for h, t, v in zip(lead, local, values, strict=True)
                ],
                "Archived forecast values",
            )
