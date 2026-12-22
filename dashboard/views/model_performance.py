"""Model Performance: is each forecast output good enough to trust, and where is it weak?

Structure (shared with the other ML pages): verdict strip, "what this means", evidence charts
with takeaways, technical detail in expanders. Every number comes from ``ModelPerformance`` or
from the pure derivations in ``dashboard.utils.insights``; nothing is estimated here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import render as render_chart
from dashboard.components.empty_states import empty_state, guard, no_city_state
from dashboard.components.intelligence import (
    callout,
    chip,
    footnote,
    readiness_badge,
    readiness_row,
    stat_strip,
)
from dashboard.components.layout import html, section
from dashboard.components.ml_viz import legend_row, takeaway
from dashboard.components.navigation import ViewContext, view_context
from dashboard.components.retro_review import render_evaluation, without_review
from dashboard.components.status_panel import origin_badge
from dashboard.services.contracts import (
    ModelFamily,
    ModelMetric,
    ModelPerformance,
    ModelVersionInfo,
    Output,
    PredictionSample,
)
from dashboard.theme.plotly_theme import apply_theme
from dashboard.theme.tokens import CHART_HEIGHT, Palette, Tone
from dashboard.utils import insights
from dashboard.utils.formatting import OUTPUT_META, esc
from dashboard.utils.timezones import fmt_local, local_hover, local_series

PFX = "aw-mp"
FAMILIES: tuple[ModelFamily, ...] = ("seasonal_naive", "sarimax", "random_forest", "lstm")
FAMILY_LABEL: dict[str, str] = {
    "seasonal_naive": "Seasonal naive",
    "sarimax": "SARIMAX",
    "random_forest": "Random Forest",
    "lstm": "PyTorch LSTM",
}
BASELINE: ModelFamily = "seasonal_naive"

# metric key -> (label, ModelMetric attribute, lower_is_better)
METRICS: dict[str, tuple[str, str, bool]] = {
    "rmse": ("RMSE", "rmse", True),
    "mae": ("MAE", "mae", True),
    "r2": ("R²", "r2", False),
    "brier": ("Brier score", "brier", True),
    "circ_mae": ("Circular MAE (°)", "circular_mae_deg", True),
}
ROLE_TONE: dict[str, Tone] = {"champion": "success", "challenger": "info", "retired": "neutral"}
STATUS_TONE: dict[str, Tone] = {"passed": "success", "failed": "critical", "pending": "info"}
# Problems first so poor performance is never buried below the fold.
VERDICT_ORDER = {"underperforming": 0, "unvalidated": 1, "marginal": 2, "no_data": 3, "ready": 4}
ALL = "All"
LIM_VAR = {
    "critical": "critical",
    "warning": "warning",
    "info": "accent",
    "success": "success",
    "neutral": "text-subtle",
}


def metric_options(output: Output) -> list[str]:
    """Valid metrics per output (first = the evaluation metric). No linear error for bearings."""
    if output == Output.WIND_DIRECTION:
        return ["circ_mae"]
    if output == Output.RAIN_PROBABILITY:
        return ["brier", "rmse", "mae", "r2"]
    return ["rmse", "mae", "r2"]


def metric_title(metric: str, output: Output) -> str:
    label, _, _ = METRICS[metric]
    unit = OUTPUT_META[output]["unit"]
    if metric in ("rmse", "mae") and unit:
        return f"{label} ({unit})"
    return label


def _family_color(p: Palette, family: str) -> str:
    return {
        "seasonal_naive": p.text_muted,
        "sarimax": p.series[4],
        "random_forest": p.series[2],
        "lstm": p.accent,
    }.get(family, p.border_strong)


def _value(m: ModelMetric, attr: str) -> float | None:
    v = getattr(m, attr)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def effective_versions(
    metrics: Sequence[ModelMetric], versions: Sequence[ModelVersionInfo]
) -> dict[str, str]:
    """Version that has evaluation metrics per family (champion > challenger > latest)."""
    rank = {"champion": 0, "challenger": 1, "retired": 2}
    out: dict[str, str] = {}
    for fam in FAMILIES:
        have = {m.model_version for m in metrics if m.model_family == fam}
        if not have:
            continue
        info = sorted(
            (v for v in versions if v.model_family == fam and v.model_version in have),
            key=lambda v: (rank[v.role], -v.registered_at.timestamp()),
        )
        out[fam] = info[0].model_version if info else sorted(have)[-1]
    return out


def aggregate(metrics: Sequence[ModelMetric], attr: str) -> tuple[float | None, int]:
    """Sample-weighted aggregate across horizons. RMSE pools squared errors."""
    num = den = 0.0
    n_total = 0
    for m in metrics:
        v = _value(m, attr)
        if v is None or m.n_samples <= 0:
            continue
        num += (v * v if attr == "rmse" else v) * m.n_samples
        den += m.n_samples
        n_total += m.n_samples
    if den == 0:
        return None, 0
    mean = num / den
    return (math.sqrt(mean) if attr == "rmse" else mean), n_total


def _wrap_residual(output: Output, diff: float) -> float:
    if output == Output.WIND_DIRECTION:
        return (diff + 180.0) % 360.0 - 180.0
    return diff


def bias_sentence(bias: float, unit: str) -> str:
    """Plain-language reading of the sign of the mean residual (predicted - actual)."""
    u = f" {unit}" if unit else ""
    if abs(bias) < 1e-9:
        return "No systematic lean: over- and under-predictions balance out."
    side = "over-predicts" if bias > 0 else "under-predicts"
    return (
        f"On average the model {side} by {abs(bias):.2f}{u} "
        f"(positive bias = predicted above what was observed)."
    )


# ------------------------------------------------------------------ pending state


def _pending_panel(p: Palette) -> None:
    section("Pending training", "What must exist before evaluation can run")
    html(
        '<div class="aw-card"><div class="aw-kv">'
        '<div class="k">Approved history</div><div class="v">Historical coverage with permitted '
        "provider terms for this city (PRD F05).</div>"
        '<div class="k">Matured labels</div><div class="v">Observed targets joined by exact UTC '
        "timestamp for every horizon from +1h to +24h.</div>"
        '<div class="k">Validation</div><div class="v">Chronological, purged train / validation / '
        "holdout splits with walk-forward folds (PRD F06).</div>"
        '<div class="k">Candidates</div><div class="v">Seasonal naive, SARIMAX, Random Forest and '
        "PyTorch LSTM compared on identical samples before any promotion.</div>"
        "</div></div>"
    )


# ------------------------------------------------------------------ verdict + readiness


def _readiness_overview(
    p: Palette, perf: ModelPerformance
) -> dict[Output, insights.OutputReadiness]:
    rows = {o: insights.output_readiness(perf, o) for o in Output}
    counts = {k: sum(r.verdict == k for r in rows.values()) for k in VERDICT_ORDER}
    pending = sum(v.validation_status == "pending" for v in perf.versions)
    below = counts["underperforming"]
    marginal = counts["marginal"] + counts["unvalidated"]
    stat_strip(
        [
            (
                "Outputs ready",
                f"{counts['ready']} of {len(rows)}",
                "Beat the seasonal-naive baseline consistently",
            ),
            (
                "Marginal",
                str(marginal),
                "Small or inconsistent gains, or champion not yet validated",
            ),
            (
                "Below baseline",
                str(below),
                "Worse than the seasonal-naive baseline" if below else "None",
            ),
            (
                "Awaiting validation",
                str(pending),
                "Registered versions with pending validation" if pending else "None pending",
            ),
        ]
    )
    problems = [OUTPUT_META[o]["label"] for o, r in rows.items() if r.verdict == "underperforming"]
    soft = [OUTPUT_META[o]["label"] for o, r in rows.items() if r.verdict == "marginal"]
    unproven = [OUTPUT_META[o]["label"] for o, r in rows.items() if r.verdict == "unvalidated"]
    parts: list[str] = []
    if problems:
        parts.append(
            f"{', '.join(problems)} currently forecast{'s' if len(problems) == 1 else ''} "
            "worse than the simple baseline, so treat those forecasts as indicative only."
        )
    if soft:
        parts.append(
            f"{', '.join(soft)} beat{'s' if len(soft) == 1 else ''} the baseline only "
            "marginally or at some horizons."
        )
    if unproven:
        parts.append(f"Not yet validated: {', '.join(unproven)}. Do not rely on these.")
    if not parts:
        parts.append("Every output with evidence beats the baseline at most horizons.")
    callout(
        p,
        " ".join(parts)
        + " Skill = 1 − model error ÷ seasonal-naive error: above 0% means better than the "
        "baseline, 0% means no better.",
        tone="warning" if problems or unproven else "info",
        icon_name="insights",
        title="What this means",
    )
    return rows


def _readiness_table(p: Palette, rows: dict[Output, insights.OutputReadiness]) -> None:
    ordered = sorted(rows.items(), key=lambda kv: (VERDICT_ORDER[kv[1].verdict], kv[0].value))
    body = "".join(readiness_row(p, r, OUTPUT_META[o]["label"]) for o, r in ordered)
    html(
        '<div class="aw-table-wrap" role="region" aria-label="Readiness of every forecast '
        'output" tabindex="0"><table class="aw-table"><caption class="aw-mp-sr">Readiness by '
        "output, problems first</caption><thead><tr><th scope='col'>Output</th>"
        "<th scope='col'>Verdict</th><th scope='col'>Mean skill</th>"
        "<th scope='col'>Horizons beating baseline</th><th scope='col'>Champion family</th>"
        f"<th scope='col'>Notes</th></tr></thead><tbody>{body}</tbody></table></div>"
    )
    footnote(
        "Verdict rule: champion validation must have "
        "passed; mean skill must be at least the promotion threshold of "
        f"{insights.promotion_min_improvement():.0%}; and the champion must beat the baseline "
        "at 75% or more of horizons, with all 24 evaluated. Below-baseline skill is always "
        "reported, whatever the validation status."
    )


# ------------------------------------------------------------------ evidence charts


def _skill_chart(
    p: Palette, output: Output, perf: ModelPerformance, readiness: insights.OutputReadiness
) -> None:
    rows = insights.skill_table(perf, output)
    if not rows:
        empty_state(p, "No skill comparison", "Baseline or model metrics are missing.")
        return
    threshold = insights.promotion_min_improvement()
    fig = go.Figure()
    fams = [f for f in FAMILIES if any(r.family == f for r in rows)]
    for fam in fams:
        pts = sorted((r for r in rows if r.family == fam), key=lambda r: r.horizon_hours)
        champ = fam == readiness.family
        fig.add_trace(
            go.Scatter(
                x=[r.horizon_hours for r in pts],
                y=[r.skill * 100 for r in pts],
                mode="lines+markers" if champ else "lines",
                name=FAMILY_LABEL[fam] + (" (champion)" if champ else ""),
                line={
                    "color": _family_color(p, fam),
                    "width": 3.2 if champ else 1.6,
                    "dash": "dash" if fam == "seasonal_naive" else "solid",
                },
                marker={"size": 5},
                opacity=1.0 if champ else 0.75,
                hovertemplate="+%{x}h · %{y:+.1f}% vs baseline<extra>"
                + FAMILY_LABEL[fam]
                + "</extra>",
            )
        )
    apply_theme(fig, p, height=CHART_HEIGHT["default"])
    fig.add_hline(
        y=0,
        line={"color": p.text, "width": 1.4},
        annotation_text="Seasonal-naive baseline (0%)",
        annotation_position="bottom left",
        annotation_font={"size": 11, "color": p.text_muted},
    )
    fig.add_hline(
        y=threshold * 100,
        line={"color": p.warning, "width": 1, "dash": "dot"},
        annotation_text=f"Promotion threshold (+{threshold:.0%})",
        annotation_position="top left",
        annotation_font={"size": 11, "color": p.warning},
    )
    fig.update_xaxes(title_text="Forecast horizon (hours ahead)", dtick=2, range=[0.5, 24.5])
    fig.update_yaxes(title_text="Skill vs seasonal-naive baseline (%)", ticksuffix="%")
    render_chart(fig, key="models_chart_skill")
    champ_rows = [r for r in rows if r.family == readiness.family]
    if champ_rows and readiness.mean_skill is not None:
        best = max(champ_rows, key=lambda r: r.skill)
        worst = min(champ_rows, key=lambda r: r.skill)
        takeaway(
            f"{FAMILY_LABEL.get(readiness.family or '', 'The champion')} averages "
            f"{readiness.mean_skill:+.0%} vs the baseline; best at +{best.horizon_hours}h "
            f"({best.skill:+.0%}), weakest at +{worst.horizon_hours}h ({worst.skill:+.0%}). "
            f"Metric: {readiness.metric}.",
            source="Evaluation records",
            prefix=PFX,
        )


def _error_chart(
    p: Palette,
    output: Output,
    metric: str,
    attr: str,
    metrics: list[ModelMetric],
    eff: dict[str, str],
    champion_family: str | None,
) -> None:
    fig = go.Figure()
    n_drawn = 0
    for fam, ver in eff.items():
        pts = sorted(
            (
                m
                for m in metrics
                if m.model_family == fam and m.model_version == ver and _value(m, attr) is not None
            ),
            key=lambda m: m.horizon_hours,
        )
        if not pts:
            continue
        n_drawn += 1
        champ = fam == champion_family
        fig.add_trace(
            go.Scatter(
                x=[m.horizon_hours for m in pts],
                y=[_value(m, attr) for m in pts],
                mode="lines+markers" if champ else "lines",
                name=FAMILY_LABEL[fam] + (" (champion)" if champ else ""),
                line={
                    "color": _family_color(p, fam),
                    "width": 3.2 if champ else 1.6,
                    "dash": "dash" if fam == "seasonal_naive" else "solid",
                },
                marker={"size": 5},
                opacity=1.0 if champ else 0.75,
                hovertemplate=f"+%{{x}}h · %{{y:.3f}}<extra>{FAMILY_LABEL[fam]}</extra>",
            )
        )
    if not n_drawn:
        empty_state(p, "No values for this metric", "Pick another metric for this output.")
        return
    apply_theme(fig, p, height=CHART_HEIGHT["default"])
    fig.update_xaxes(title_text="Forecast horizon (hours ahead)", dtick=2, range=[0.5, 24.5])
    fig.update_yaxes(title_text=metric_title(metric, output))
    render_chart(fig, key="models_chart_horizon")
    lower = METRICS[metric][2]
    takeaway(
        f"{metric_title(metric, output)}: {'lower' if lower else 'higher'} is better. "
        "Seasonal naive is drawn as a dashed grey line for reference.",
        source="Evaluation records",
        prefix=PFX,
    )


def _comparison_table(
    p: Palette,
    output: Output,
    versions: list[ModelVersionInfo],
    metrics: list[ModelMetric],
    skills: list[insights.SkillRow],
    tz: str,
) -> None:
    order = {"champion": 0, "challenger": 1, "retired": 2}
    metric_key = metric_options(output)[0]
    _, attr, _ = METRICS[metric_key]
    have = {(m.model_family, m.model_version) for m in metrics}
    body = []
    for v in sorted(versions, key=lambda v: (order[v.role], -v.registered_at.timestamp())):
        fam_skill = [s.skill for s in skills if s.family == v.model_family]
        evaluated = (v.model_family, v.model_version) in have
        if evaluated:
            agg, _n = aggregate(
                [
                    m
                    for m in metrics
                    if m.model_family == v.model_family and m.model_version == v.model_version
                ],
                attr,
            )
        else:
            agg = None
        skill_cell = f"{sum(fam_skill) / len(fam_skill):+.0%}" if fam_skill and evaluated else "—"
        err_cell = "—" if agg is None else f"{agg:.3f}"
        period = (
            f"{fmt_local(v.training_start, tz, '%d %b %Y')} – "
            f"{fmt_local(v.training_end, tz, '%d %b %Y')}"
        )
        status_tone = STATUS_TONE[v.validation_status]
        status_glyph = {"passed": "check_circle", "failed": "cancel", "pending": "hourglass_top"}[
            v.validation_status
        ]
        body.append(
            f"<tr><th scope='row'>{esc(FAMILY_LABEL[v.model_family])}"
            f"<div class='aw-mp-sub aw-mono'>{esc(v.model_version)}</div></th>"
            f"<td>{chip(p, v.role.title(), tone=ROLE_TONE[v.role])}</td>"
            f"<td>{chip(p, v.validation_status.title(), tone=status_tone, icon_name=status_glyph)}"
            "</td>"
            f"<td class='num'>{esc(err_cell)}</td><td class='num'>{esc(skill_cell)}</td>"
            f"<td>{esc(period)}</td><td class='aw-mono'>{esc(v.feature_version)}</td></tr>"
        )
    html(
        '<div class="aw-table-wrap" role="region" aria-label="Model versions for this output" '
        'tabindex="0"><table class="aw-table"><thead><tr><th scope="col">Model</th>'
        '<th scope="col">Role</th><th scope="col">Validation</th>'
        f'<th scope="col">{esc(metric_title(metric_key, output))} (all horizons)</th>'
        '<th scope="col">Mean skill</th><th scope="col">Training window</th>'
        f'<th scope="col">Feature version</th></tr></thead><tbody>{"".join(body)}</tbody>'
        "</table></div>"
    )
    footnote(
        "Retired versions are kept for rollback and have no current evaluation. "
        "Seasonal naive is the baseline, so its skill is 0% by definition."
    )


def _filter_predictions(
    preds: Sequence[PredictionSample], output: Output, family: str
) -> list[PredictionSample]:
    return [x for x in preds if x.output == output and x.model_family == family]


def _prediction_section(
    p: Palette,
    ctx: ViewContext,
    perf: ModelPerformance,
    output: Output,
    champion_family: str | None,
) -> None:
    meta = OUTPUT_META[output]
    unit = meta["unit"]
    preds = perf.predictions
    fams = [f for f in FAMILIES if _filter_predictions(preds, output, f)]
    if not fams:
        empty_state(
            p,
            "No prediction records",
            "No held-out predictions are stored for this output.",
            icon_name="query_stats",
        )
        return
    default_fam = champion_family if champion_family in fams else fams[0]
    c1, c2 = st.columns(2)
    with c1:
        fam = st.selectbox(
            "Model",
            fams,
            index=fams.index(default_fam),
            format_func=lambda f: FAMILY_LABEL[f],
            key="models_pred_family",
        )
    fam_preds = _filter_predictions(preds, output, fam)
    avail = sorted({x.horizon_hours for x in fam_preds})
    with c2:
        h_sel = st.selectbox(
            "Horizon",
            avail,
            format_func=lambda h: f"+{h}h",
            key="models_pred_horizon",
            help="Only horizons with stored held-out predictions are offered.",
        )
    sel = sorted((x for x in fam_preds if x.horizon_hours == h_sel), key=lambda x: x.valid_at)
    ats = [x.valid_at for x in sel]
    actual = [x.actual for x in sel]
    pred = [x.predicted for x in sel]
    hover = local_hover(ats, ctx.tz)

    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=local_series(ats, ctx.tz),
                y=actual,
                mode="lines",
                name="Observed",
                line={"color": p.observed, "width": 2},
                customdata=hover,
                hovertemplate="%{customdata}<br>%{y:.2f} " + unit + "<extra>Observed</extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=local_series(ats, ctx.tz),
                y=pred,
                mode="lines",
                name=f"Predicted ({FAMILY_LABEL[fam]})",
                line={"color": _family_color(p, fam), "width": 2, "dash": "dash"},
                customdata=hover,
                hovertemplate="%{customdata}<br>%{y:.2f} " + unit + "<extra>Predicted</extra>",
            )
        )
        apply_theme(fig, p, height=CHART_HEIGHT["default"])
        fig.update_yaxes(title_text=f"{meta['label']} ({unit})" if unit else meta["label"])
        fig.update_xaxes(title_text=f"Valid time (local, {ctx.tz})", tickformat="%H:%M\n%d %b")
        render_chart(fig, key="models_chart_ts")
    with right:
        lo = min([*actual, *pred], default=0.0)
        hi = max([*actual, *pred], default=1.0)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                name="Perfect (predicted = observed)",
                line={"color": p.text_subtle, "width": 1, "dash": "dot"},
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=actual,
                y=pred,
                mode="markers",
                name="Records",
                marker={"color": _family_color(p, fam), "size": 6, "opacity": 0.75},
                customdata=hover,
                hovertemplate="%{customdata}<br>Observed %{x:.2f}<br>Predicted %{y:.2f}"
                "<extra></extra>",
            )
        )
        apply_theme(fig, p, height=CHART_HEIGHT["default"])
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title_text=f"Observed ({unit})" if unit else "Observed")
        fig.update_yaxes(title_text=f"Predicted ({unit})" if unit else "Predicted")
        render_chart(fig, key="models_chart_parity")
    takeaway(
        f"{FAMILY_LABEL[fam]} at +{h_sel}h over {len(sel)} held-out hours. Points on the dotted "
        "line would be perfect predictions.",
        source="Held-out predictions" + (" (demonstration)" if perf.origin == "demo" else ""),
        prefix=PFX,
    )

    # Error distribution + plain explanation. All-horizon residuals come from the shared helper.
    residuals = [_wrap_residual(output, b - a) for a, b in zip(actual, pred, strict=True)]
    stats = insights.summarize_errors(residuals)
    section("How big are the errors?", f"Predicted − observed · {FAMILY_LABEL[fam]} · +{h_sel}h")
    if stats is None:
        empty_state(p, "No residuals", "No records at this horizon.")
        return
    stat_strip(
        [
            ("Bias (mean error)", f"{stats['bias']:+.2f} {esc(unit)}", "Predicted − observed"),
            ("MAE", f"{stats['mae']:.2f} {esc(unit)}", "Typical miss size"),
            ("RMSE", f"{stats['rmse']:.2f} {esc(unit)}", "Penalises large misses"),
            (
                "90th percentile",
                f"{stats['p90_abs']:.2f} {esc(unit)}",
                "9 in 10 misses are smaller",
            ),
            ("Records", f"{int(stats['n'])}", "Held-out hours"),
        ]
    )
    cl, cr = st.columns([3, 2])
    with cl:
        fig = go.Figure(
            go.Histogram(
                x=residuals,
                nbinsx=24,
                marker={"color": _family_color(p, fam), "line": {"color": p.surface, "width": 1}},
                hovertemplate="Error %{x}<br>%{y} records<extra></extra>",
            )
        )
        apply_theme(fig, p, height=CHART_HEIGHT["compact"], legend=False)
        fig.update_layout(hovermode="closest", bargap=0.04)
        fig.add_vline(
            x=0,
            line={"color": p.text_muted, "width": 1, "dash": "dot"},
        )
        fig.add_vline(
            x=stats["bias"],
            line={"color": p.warning, "width": 1.4},
            annotation_text="Mean error",
            annotation_position="top",
            annotation_font={"size": 10, "color": p.warning},
        )
        fig.update_xaxes(title_text=f"Error ({unit})" if unit else "Error")
        fig.update_yaxes(title_text="Records")
        render_chart(fig, key="models_chart_resid")
    with cr:
        callout(
            p,
            bias_sentence(stats["bias"], unit)
            + (
                " Wind direction errors use the shortest arc around the compass."
                if output == Output.WIND_DIRECTION
                else ""
            ),
            tone="info",
            icon_name="balance",
            title="Reading the bias",
        )
    if len(avail) > 1:
        all_res = insights.error_distribution(perf, output, fam)
        all_stats = insights.summarize_errors([_wrap_residual(output, r) for r in all_res])
        if all_stats:
            footnote(
                f"Across all {int(all_stats['n'])} stored hours for this model "
                f"(horizons {', '.join(f'+{h}h' for h in avail)}): bias {all_stats['bias']:+.2f}, "
                f"MAE {all_stats['mae']:.2f}, RMSE {all_stats['rmse']:.2f} {unit}".rstrip()
                + "."
            )


def _limitations(
    p: Palette,
    output: Output,
    readiness: insights.OutputReadiness,
    versions: list[ModelVersionInfo],
    perf: ModelPerformance,
) -> None:
    label = OUTPUT_META[output]["label"]
    items: list[tuple[Tone, str]] = []
    for note in readiness.notes:
        tone: Tone = "critical" if readiness.verdict == "underperforming" else "warning"
        items.append((tone, note[0].upper() + note[1:] + "."))
    for v in versions:
        if v.validation_status == "pending":
            items.append(
                (
                    "info",
                    f"{FAMILY_LABEL[v.model_family]} {v.role} {v.model_version} is pending "
                    "validation and is not used for forecasts.",
                )
            )
        elif v.validation_status == "failed":
            items.append(("critical", f"{v.model_version} failed validation."))
    horizons = {x.horizon_hours for x in perf.predictions if x.output == output}
    if horizons:
        items.append(
            (
                "neutral",
                "Held-out prediction records exist only for "
                + ", ".join(f"+{h}h" for h in sorted(horizons))
                + "; other horizons are evaluated through metrics only.",
            )
        )
    samples = readiness.samples
    if samples:
        items.append(("neutral", f"Champion evaluated on {samples:,} matured samples in total."))
    if output == Output.WIND_DIRECTION:
        items.append(
            ("neutral", "Bearings are scored with circular error; linear RMSE/R² do not apply.")
        )
    if not items:
        items.append(("success", f"No limitations were derived for {label}."))
    lis = "".join(
        f'<li class="{PFX}-lim" style="--aw-tone:var(--aw-{LIM_VAR[t]})">{esc(text)}</li>'
        for t, text in items
    )
    html(f'<ul class="{PFX}-lims" aria-label="Limitations for {esc(label)}">{lis}</ul>')


def _loss_chart(p: Palette, output: Output, perf: ModelPerformance) -> None:
    hist = sorted(
        (h for h in perf.history if h.output == output and h.model_family == "lstm"),
        key=lambda h: h.epoch,
    )
    if not hist:
        empty_state(
            p,
            "No loss history",
            "No LSTM training history is recorded for this output.",
            icon_name="show_chart",
        )
        return
    fig = go.Figure()
    epochs = [h.epoch for h in hist]
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[h.train_loss for h in hist],
            mode="lines",
            name="Training loss",
            line={"color": p.accent, "width": 2},
            hovertemplate="Epoch %{x} · %{y:.4f}<extra>Training</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=[h.validation_loss for h in hist],
            mode="lines",
            name="Validation loss",
            line={"color": p.warning, "width": 2, "dash": "dash"},
            hovertemplate="Epoch %{x} · %{y:.4f}<extra>Validation</extra>",
        )
    )
    apply_theme(fig, p, height=CHART_HEIGHT["compact"])
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="Loss (MSE, scaled units)")
    render_chart(fig, key="models_chart_loss")
    gap = hist[-1].validation_loss - hist[-1].train_loss
    takeaway(
        f"Final epoch: training {hist[-1].train_loss:.4f}, "
        f"validation {hist[-1].validation_loss:.4f} "
        f"(validation {'above' if gap > 0 else 'at or below'} training by {abs(gap):.4f}). "
        "A widening gap suggests over-fitting.",
        source="Training history",
        prefix=PFX,
    )


def _metrics_table(
    output: Output, metrics: list[ModelMetric], eff: dict[str, str], horizon: int | None
) -> None:
    rows = []
    for fam, ver in eff.items():
        row: dict[str, object] = {"Model": FAMILY_LABEL[fam], "Version": ver}
        n_seen = 0
        sel = [m for m in metrics if m.model_family == fam and m.model_version == ver]
        if horizon is not None:
            sel = [m for m in sel if m.horizon_hours == horizon]
        for key in metric_options(output):
            _, attr, _ = METRICS[key]
            val, n = aggregate(sel, attr)
            row[metric_title(key, output)] = val
            n_seen = max(n_seen, n)
        row["Samples"] = n_seen
        rows.append(row)
    cfg = {
        metric_title(k, output): st.column_config.NumberColumn(format="%.3f")
        for k in metric_options(output)
    }
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={"Samples": st.column_config.NumberColumn(format="%d"), **cfg},
    )


# ------------------------------------------------------------------ page


def render() -> None:
    ctx = view_context()
    p = ctx.palette
    if ctx.city is None:
        no_city_state(p, ctx.service.mode)
        return
    if render_evaluation(ctx):
        return
    perf = ctx.service.get_model_performance(ctx.city.city_id)
    if not guard(p, without_review(perf.availability), subject="Model evaluation"):
        _pending_panel(p)
        return
    prov = origin_badge(p, perf.origin, "AgentWeather")
    demo_note = (
        " Demonstration evaluation records — not real model results."
        if perf.origin == "demo"
        else ""
    )
    html(
        f'<div class="{PFX}-lead">{prov}<span>Is each forecast output trustworthy, and where is it '
        f"weak?{esc(demo_note)}</span></div>"
    )

    # (1) verdict strip, (2) what this means, readiness of all outputs
    section("Readiness of all eight outputs", f"{ctx.city.name} · problems listed first")
    readiness = _readiness_overview(p, perf)
    _readiness_table(p, readiness)

    # (3) evidence for one output
    section("Inspect one output", "Skill, error, versions and held-out predictions")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        output = st.selectbox(
            "Output",
            list(Output),
            format_func=lambda o: (
                OUTPUT_META[o]["label"]
                + (f" ({OUTPUT_META[o]['unit']})" if OUTPUT_META[o]["unit"] else "")
            ),
            key="models_output",
        )
    opts = metric_options(output)
    with c2:
        metric = st.selectbox(
            "Error metric",
            opts,
            format_func=lambda k: METRICS[k][0],
            key="models_metric",
            help="The first option is the evaluation metric for this output.",
        )
    _, attr, _ = METRICS[metric]
    out_versions = [v for v in perf.versions if v.output == output]
    metrics = [m for m in perf.metrics if m.output == output]
    if not out_versions or not metrics:
        empty_state(
            p,
            "No evaluation results for this output",
            "No registered versions or validation metrics were reported for "
            f"{OUTPUT_META[output]['label']}.",
            icon_name="analytics",
        )
        _pending_panel(p)
        return
    ready = readiness[output]
    eff = effective_versions(metrics, out_versions)
    champion = next((v for v in out_versions if v.role == "champion"), None)
    champion_family = champion.model_family if champion else None
    html(
        f'<div class="{PFX}-verdict">{readiness_badge(p, ready.verdict)}'
        f"<span>{esc(OUTPUT_META[output]['label'])} champion: "
        f"{esc(FAMILY_LABEL.get(ready.family or '', '—'))}"
        f"{' · ' + esc(ready.version) if ready.version else ''}</span></div>"
    )

    section("Does it beat the baseline?", "Skill by forecast horizon")
    legend_row(
        p,
        [
            ("trending_up", "Above 0% = better than baseline", "success"),
            ("trending_down", "Below 0% = worse than baseline", "critical"),
        ],
        label="How to read the skill chart",
        prefix=PFX,
    )
    _skill_chart(p, output, perf, ready)

    section("Forecast error by horizon", metric_title(metric, output))
    _error_chart(p, output, metric, attr, metrics, eff, champion_family)

    section("Model comparison", "Champion, challenger and retired versions")
    _comparison_table(p, output, out_versions, metrics, insights.skill_table(perf, output), ctx.tz)

    section("Historical vs predicted", "Held-out evaluation records")
    _prediction_section(p, ctx, perf, output, champion_family)

    section("Limitations", f"Derived from the evidence for {OUTPUT_META[output]['label']}")
    _limitations(p, output, ready, out_versions, perf)

    # (4) technical detail
    with st.expander("Training history (PyTorch LSTM loss)"):
        _loss_chart(p, output, perf)
    with st.expander("Full metrics table"):
        horizon_opts = [ALL, *sorted({m.horizon_hours for m in metrics})]
        hz = st.selectbox(
            "Horizon",
            horizon_opts,
            format_func=lambda h: "All horizons (sample-weighted)" if h == ALL else f"+{h}h",
            key="models_horizon",
        )
        _metrics_table(output, metrics, eff, None if hz == ALL else int(hz))
        if output == Output.WIND_DIRECTION:
            st.caption(
                "Wind direction is evaluated as a bearing with shortest-arc error; linear RMSE, "
                "MAE and R² are not valid for circular values."
            )
        else:
            st.caption(
                "All horizons: RMSE pools squared errors; other metrics are sample-weighted means."
            )


if __name__ == "__main__":
    render()
