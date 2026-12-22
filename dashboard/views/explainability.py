"""Explainable AI: what drove a forecast, shown from stored explanation artifacts only.

Structure (shared with the other ML pages): summary strip, "what this means", evidence charts
with takeaways, technical detail in expanders. SHAP is never computed here; every value is read
from ``ExplanationBundle`` and the driver sentences are derived from those stored values.
"""

from __future__ import annotations

import zlib
from collections import defaultdict

import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import render as render_chart
from dashboard.components.empty_states import empty_state, guard, no_city_state
from dashboard.components.intelligence import callout, footnote, stat_strip, summary_panel
from dashboard.components.layout import html, kv_list, section
from dashboard.components.ml_viz import legend_row, takeaway
from dashboard.components.navigation import view_context
from dashboard.components.retro_review import render_explanation, without_review
from dashboard.components.status_panel import availability_badge, origin_badge
from dashboard.services.contracts import ExplanationBundle, Output, PredictionExplanation
from dashboard.theme.plotly_theme import apply_theme
from dashboard.theme.tokens import CHART_HEIGHT, Palette
from dashboard.utils.formatting import OUTPUT_META, esc, safe
from dashboard.utils.timezones import fmt_local

PFX = "aw-xai"
FAMILY_LABEL = {
    "seasonal_naive": "Seasonal naive",
    "sarimax": "SARIMAX",
    "random_forest": "Random Forest",
    "lstm": "PyTorch LSTM",
}
INTERPRETATION = {
    "random_forest": (
        "TreeSHAP gives exact Shapley attributions for tree ensembles: each contribution is "
        "the feature's additive effect on the prediction relative to the base value."
    ),
    "lstm": (
        "Attributions for the LSTM are approximate and sequence-aware explanations are not "
        "supported; treat them as indicative sensitivities, not exact decompositions."
    ),
    "sarimax": (
        "SARIMAX is a statistical model; its explanation reflects exogenous coefficients, "
        "not tree-style Shapley values."
    ),
    "seasonal_naive": (
        "Seasonal naive repeats the historical seasonal-hour value and has no learned features "
        "to explain."
    ),
}
TOP_N = 12
WATERFALL_N = 10
UP_LABEL = "Raises the prediction (+)"
DOWN_LABEL = "Lowers the prediction (−)"


def _lc(label: str) -> str:
    """Lower-case a label for running text, keeping acronyms (AQI, UV) intact."""
    return label if label.isupper() or label.startswith("UV") else label.lower()


def _jitter(feature: str, i: int) -> float:
    """Deterministic jitter in [-0.3, 0.3]: identical on every rerun."""
    return (zlib.crc32(f"{feature}:{i}".encode()) % 1000) / 1000 * 0.6 - 0.3


def _fmt_unit(output: Output, value: float, *, signed: bool = False) -> str:
    unit = OUTPUT_META[output]["unit"]
    dec = int(OUTPUT_META[output]["decimals"]) + 1
    num = f"{value:+.{dec}f}" if signed else f"{value:.{dec}f}"
    sep = "" if unit in ("°C", "%", "°", "") else " "
    return f"{num}{sep}{unit}"


# ------------------------------------------------------------------ derived text


def driver_lines(pe: PredictionExplanation, output: Output) -> list[str]:
    """Plain-language drivers for one stored prediction, derived only from its contributions."""
    label = _lc(OUTPUT_META[output]["label"])
    lines = [
        f"Predicted {label} {_fmt_unit(output, pe.predicted_value)} for +{pe.horizon_hours}h, "
        f"{_fmt_unit(output, pe.predicted_value - pe.base_value, signed=True)} versus the model's "
        f"base value of {_fmt_unit(output, pe.base_value)}."
    ]
    ups = sorted((c for c in pe.contributions if c.contribution > 0), key=lambda c: -c.contribution)
    downs = sorted(
        (c for c in pe.contributions if c.contribution < 0), key=lambda c: c.contribution
    )

    def describe(c) -> str:  # noqa: ANN001
        val = "" if c.feature_value is None else f" (feature value {c.feature_value:.3g})"
        return f"{c.feature} {_fmt_unit(output, c.contribution, signed=True)}{val}"

    if ups:
        lines.append(f"Largest upward contribution: {describe(ups[0])}.")
    if downs:
        lines.append(f"Largest downward contribution: {describe(downs[0])}.")
    if len(pe.contributions) > 2:
        top2 = sorted(pe.contributions, key=lambda c: -abs(c.contribution))[:2]
        total = sum(abs(c.contribution) for c in pe.contributions)
        if total > 0:
            share = sum(abs(c.contribution) for c in top2) / total
            lines.append(
                f"{top2[0].feature} and {top2[1].feature} account for {share:.0%} of the total "
                "absolute contribution for this prediction."
            )
    return lines


def global_lines(bundle: ExplanationBundle) -> list[str]:
    top = sorted(bundle.global_importance, key=lambda f: -f.importance)[:3]
    if not top:
        return []
    return [
        "Most influential features overall: "
        + ", ".join(f"{f.feature} ({f.importance:.3g})" for f in top)
        + "."
    ]


def additivity(pe: PredictionExplanation) -> tuple[bool, float]:
    total = pe.base_value + sum(c.contribution for c in pe.contributions)
    tol = max(1e-6, 1e-3 * max(1.0, abs(pe.predicted_value)))
    return abs(total - pe.predicted_value) <= tol, total


# ------------------------------------------------------------------ charts


def _importance_chart(p: Palette, bundle: ExplanationBundle) -> None:
    top = sorted(bundle.global_importance, key=lambda f: f.importance, reverse=True)[:TOP_N]
    if not top:
        empty_state(p, "No importance values", "The artifact has no global importance.")
        return
    unit = OUTPUT_META[bundle.output]["unit"]
    top = list(reversed(top))  # Plotly draws the first category at the bottom.
    fig = go.Figure(
        go.Bar(
            x=[f.importance for f in top],
            y=[f.feature for f in top],
            orientation="h",
            marker_color=p.accent,
            hovertemplate="%{y}<br>Mean |SHAP| %{x:.4f}<extra></extra>",
        )
    )
    apply_theme(fig, p, height=CHART_HEIGHT["tall"], legend=False)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text=f"Mean |SHAP value| ({unit})" if unit else "Mean |SHAP value|")
    fig.update_yaxes(title_text="Feature")
    render_chart(fig, key="xai_chart_importance")
    takeaway(
        f"{top[-1].feature} moves {_lc(OUTPUT_META[bundle.output]['label'])} the most on "
        f"average ({top[-1].importance:.3g}{(' ' + unit) if unit else ''} per prediction). "
        "Importance ignores direction; see the summary plot for sign.",
        source="Stored global importance",
        prefix=PFX,
    )


def _beeswarm(p: Palette, bundle: ExplanationBundle) -> None:
    by_feature: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for i, s in enumerate(bundle.shap_samples):
        by_feature[s.feature].append((i, s.shap_value, s.feature_value_norm))
    if not by_feature:
        empty_state(p, "No SHAP samples", "The artifact has no per-sample SHAP values.")
        return
    unit = OUTPUT_META[bundle.output]["unit"]
    order = sorted(
        by_feature,
        key=lambda f: -sum(abs(v) for _, v, _ in by_feature[f]) / len(by_feature[f]),
    )[:TOP_N]
    xs: list[float] = []
    ys: list[float] = []
    cs: list[float] = []
    names: list[str] = []
    for rank, feat in enumerate(order):
        ypos = len(order) - 1 - rank  # largest mean |SHAP| at the top
        for i, shap, norm in by_feature[feat]:
            xs.append(shap)
            ys.append(ypos + _jitter(feat, i))
            cs.append(norm)
            names.append(feat)
    fig = go.Figure(
        go.Scattergl(
            x=xs,
            y=ys,
            mode="markers",
            marker={
                "size": 6,
                "opacity": 0.8,
                "color": cs,
                "cmin": 0,
                "cmax": 1,
                "colorscale": [[0, p.accent_2], [1, p.warning]],
                "colorbar": {
                    "title": {"text": "Feature value", "font": {"size": 10}},
                    "tickvals": [0, 1],
                    "ticktext": ["Low", "High"],
                    "thickness": 8,
                    "len": 0.6,
                    "tickfont": {"size": 10, "color": p.text_muted},
                },
            },
            customdata=list(zip(names, cs, strict=True)),
            hovertemplate="%{customdata[0]}<br>SHAP %{x:+.4f}<br>"
            "Relative feature value %{customdata[1]:.2f}<extra></extra>",
        )
    )
    apply_theme(fig, p, height=CHART_HEIGHT["tall"], legend=False)
    fig.update_layout(hovermode="closest")
    fig.add_vline(
        x=0,
        line={"color": p.text_muted, "width": 1, "dash": "dot"},
        annotation_text="No effect",
        annotation_position="top",
        annotation_font={"size": 10, "color": p.text_muted},
    )
    fig.update_yaxes(
        tickmode="array",
        tickvals=list(range(len(order))),
        ticktext=list(reversed(order)),
        title_text="Feature (ordered by mean |SHAP|)",
    )
    fig.update_xaxes(title_text=f"SHAP value ({unit})" if unit else "SHAP value")
    legend_row(
        p,
        [
            ("arrow_back", "Left of zero lowers the prediction", "neutral"),
            ("arrow_forward", "Right of zero raises it", "neutral"),
        ],
        label="How to read the summary plot",
        prefix=PFX,
    )
    render_chart(fig, key="xai_chart_beeswarm")
    takeaway(
        "Each dot is one stored sample. Dot colour is the feature's relative value (low to high); "
        "position is its effect on the prediction.",
        source="Stored SHAP samples",
        prefix=PFX,
    )


def _prediction_label(pe: PredictionExplanation, tz: str) -> str:
    return f"{fmt_local(pe.valid_at, tz, '%d %b %H:%M')} · +{pe.horizon_hours}h"


def _waterfall_figure(p: Palette, pe: PredictionExplanation, output: Output) -> go.Figure:
    unit = OUTPUT_META[output]["unit"]
    dec = int(OUTPUT_META[output]["decimals"]) + 2
    ranked = sorted(pe.contributions, key=lambda c: abs(c.contribution), reverse=True)
    shown, rest = ranked[:WATERFALL_N], ranked[WATERFALL_N:]
    names = ["Base value", *[c.feature for c in shown]]
    values = [pe.base_value, *[c.contribution for c in shown]]
    measures = ["absolute", *["relative"] * len(shown)]
    if rest:
        names.append(f"{len(rest)} other features")
        values.append(sum(c.contribution for c in rest))
        measures.append("relative")
    names.append("Prediction")
    values.append(pe.predicted_value)
    measures.append("total")
    fig = go.Figure(
        go.Waterfall(
            x=names,
            y=values,
            measure=measures,
            text=[
                f"{v:+.{dec}f}" if m == "relative" else f"{v:.{dec}f}"
                for v, m in zip(values, measures, strict=True)
            ],
            textposition="outside",
            increasing={"marker": {"color": p.warning}},
            decreasing={"marker": {"color": p.accent_2}},
            totals={"marker": {"color": p.border_strong}},
            connector={"line": {"color": p.border_strong, "width": 1}},
            hovertemplate="%{x}<br>%{text}<extra></extra>",
        )
    )
    apply_theme(fig, p, height=CHART_HEIGHT["tall"], legend=False)
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_xaxes(title_text="Feature", tickangle=-35)
    fig.update_yaxes(title_text=f"Predicted value ({unit})" if unit else "Predicted value")
    level, run = [], 0.0
    for v, m in zip(values, measures, strict=True):
        run = v if m != "relative" else run + v
        level.append(run)
    lo, hi = min(level), max(level)
    pad = max((hi - lo) * 0.25, abs(hi) * 0.01, 1e-6)
    fig.update_yaxes(range=[lo - pad, hi + pad], rangemode="normal")
    return fig


def _dependence(p: Palette, bundle: ExplanationBundle) -> None:
    feats = sorted({d.feature for d in bundle.dependence})
    if not feats:
        empty_state(p, "No dependence data", "The artifact has no dependence points.")
        return
    unit = OUTPUT_META[bundle.output]["unit"]
    default = next(
        (
            f.feature
            for f in sorted(bundle.global_importance, key=lambda f: -f.importance)
            if f.feature in feats
        ),
        feats[0],
    )
    feat = st.selectbox("Feature", feats, index=feats.index(default), key="xai_feature")
    pts = sorted((d for d in bundle.dependence if d.feature == feat), key=lambda d: d.feature_value)
    fig = go.Figure(
        go.Scatter(
            x=[d.feature_value for d in pts],
            y=[d.shap_value for d in pts],
            mode="markers",
            marker={"color": p.accent, "size": 7, "opacity": 0.75},
            hovertemplate="Feature value %{x:.3f}<br>SHAP %{y:+.4f}<extra></extra>",
        )
    )
    apply_theme(fig, p, height=CHART_HEIGHT["default"], legend=False)
    fig.update_layout(hovermode="closest")
    fig.add_hline(
        y=0,
        line={"color": p.text_muted, "width": 1, "dash": "dot"},
        annotation_text="No effect",
        annotation_position="bottom right",
        annotation_font={"size": 10, "color": p.text_muted},
    )
    fig.update_xaxes(title_text=f"{feat} (feature value)")
    fig.update_yaxes(title_text=f"SHAP value ({unit})" if unit else "SHAP value")
    render_chart(fig, key="xai_chart_dependence")
    if len(pts) >= 4:
        half = len(pts) // 2
        low = sum(d.shap_value for d in pts[:half]) / half
        high = sum(d.shap_value for d in pts[half:]) / (len(pts) - half)
        trend = "higher" if high > low else "lower"
        takeaway(
            f"Higher {feat} values are associated with a {trend} contribution on average "
            f"(lower half {low:+.3g}, upper half {high:+.3g}). This describes the model, "
            "not a causal effect.",
            source="Stored dependence points",
            prefix=PFX,
        )


# ------------------------------------------------------------------ page


def _prediction_block(p: Palette, bundle: ExplanationBundle, tz: str) -> None:
    preds = bundle.predictions
    if not preds:
        empty_state(p, "No prediction explanations", "The artifact has no per-prediction data.")
        return
    labels = [_prediction_label(pe, tz) for pe in preds]
    idx = st.selectbox(
        "Prediction",
        range(len(preds)),
        format_func=lambda i: labels[i],
        key="xai_prediction",
    )
    pe = preds[idx]
    unit = OUTPUT_META[bundle.output]["unit"]
    summary_panel(
        p,
        driver_lines(pe, bundle.output),
        title="Top drivers for this prediction",
        provenance="Derived from stored SHAP contributions",
    )
    legend_row(
        p,
        [
            ("arrow_upward", UP_LABEL, "warning"),
            ("arrow_downward", DOWN_LABEL, "demo"),
            ("flag", "Base value and final prediction are grey totals", "neutral"),
        ],
        label="How to read the waterfall",
        prefix=PFX,
    )
    render_chart(_waterfall_figure(p, pe, bundle.output), key="xai_chart_waterfall")
    takeaway(
        "Starts at the base value (the model's average output) and adds each feature's "
        "contribution to reach the prediction.",
        source="Stored per-prediction SHAP",
        prefix=PFX,
    )
    ok, total = additivity(pe)
    dec = int(OUTPUT_META[bundle.output]["decimals"]) + 2
    with st.expander("Contribution table and additivity check"):
        st.caption(
            f"Additivity check {'passed' if ok else 'FAILED'}: base {pe.base_value:.{dec}f} + "
            f"Σ contributions {sum(c.contribution for c in pe.contributions):+.{dec}f} = "
            f"{total:.{dec}f} vs prediction {pe.predicted_value:.{dec}f}."
        )
        ranked = sorted(pe.contributions, key=lambda c: abs(c.contribution), reverse=True)
        st.dataframe(
            [
                {
                    "Feature": c.feature,
                    "Direction": "raises (+)" if c.contribution > 0 else "lowers (−)",
                    "Feature value": c.feature_value,
                    "Contribution": c.contribution,
                }
                for c in ranked
            ],
            hide_index=True,
            width="stretch",
            height=min(36 * (len(ranked) + 1) + 4, 320),
            column_config={
                "Feature value": st.column_config.NumberColumn(format="%.3f"),
                "Contribution": st.column_config.NumberColumn(
                    f"Contribution ({unit})" if unit else "Contribution", format="%+.4f"
                ),
            },
        )


def render() -> None:
    ctx = view_context()
    p = ctx.palette
    if ctx.city is None:
        no_city_state(p, ctx.service.mode)
        return
    output = st.selectbox(
        "Output",
        list(Output),
        index=list(Output).index(Output.TEMPERATURE) if ctx.service.mode == "live" else 0,
        format_func=lambda o: (
            OUTPUT_META[o]["label"]
            + (f" ({OUTPUT_META[o]['unit']})" if OUTPUT_META[o]["unit"] else "")
        ),
        key="xai_output",
    )
    if render_explanation(ctx, output):
        return
    bundle = ctx.service.get_explanations(ctx.city.city_id, output)
    if bundle.unsupported_note:
        html(f'<div style="margin-bottom:8px">{availability_badge(p, bundle.availability)}</div>')
        empty_state(
            p,
            f"Explanations not supported for {OUTPUT_META[output]['label']}",
            safe(bundle.unsupported_note),
            icon_name="info",
            tone="info",
        )
        if ctx.service.mode == "demo":
            callout(
                p,
                "The demonstration includes evaluation for this output. "
                "See Model Performance for the sample scores.",
                title="What this means",
            )
        if not bundle.availability.ok or not bundle.global_importance:
            return
    elif not guard(p, without_review(bundle.availability), subject="Explanation artifact"):
        return

    family = FAMILY_LABEL.get(bundle.model_family or "", "—")
    label = OUTPUT_META[output]["label"]
    top = max(bundle.global_importance, key=lambda f: f.importance, default=None)
    demo = (
        " Demonstration explanations — not real model attributions."
        if bundle.origin == "demo"
        else ""
    )
    html(
        f'<div class="{PFX}-lead">{origin_badge(p, bundle.origin, "AgentWeather")}'
        f"<span>What drives the {esc(_lc(label))} forecast?{esc(demo)}</span></div>"
    )
    stat_strip(
        [
            ("Explained model", esc(family), esc(bundle.model_version or "version unknown")),
            ("Method", esc(bundle.method or "—"), "Pre-computed by the training pipeline"),
            (
                "Strongest driver",
                esc(top.feature) if top else "—",
                f"Mean |SHAP| {top.importance:.3g}" if top else None,
            ),
            ("Features explained", str(len(bundle.global_importance)), "In the stored ranking"),
        ]
    )
    callout(
        p,
        "SHAP shows how the model arrived at a number, not why the weather behaves that way. "
        "A feature that raises the prediction is a model input the model leans on, not a cause. "
        + (INTERPRETATION.get(bundle.model_family or "") or ""),
        icon_name="psychology",
        title="What this means",
    )

    section("Why this prediction?", f"{label} · {ctx.city.name}")
    _prediction_block(p, bundle, ctx.tz)

    section("What matters overall?", "Global importance and effect direction")
    left, right = st.columns(2)
    with left:
        html(f'<h3 class="{PFX}-h3">Importance ranking</h3>')
        _importance_chart(p, bundle)
    with right:
        html(f'<h3 class="{PFX}-h3">Summary plot</h3>')
        _beeswarm(p, bundle)
    for line in global_lines(bundle):
        footnote(line)

    section("How does one feature behave?", "Feature value vs SHAP value")
    _dependence(p, bundle)

    with st.expander("Technical details of this explanation"):
        rows = [
            ("Model family", esc(family)),
            ("Model version", f'<span class="aw-mono">{esc(bundle.model_version or "—")}</span>'),
            (
                "Feature version",
                f'<span class="aw-mono">{esc(bundle.feature_version or "—")}</span>',
            ),
            ("Method", esc(bundle.method or "—")),
            ("Created", esc(fmt_local(bundle.created_at, ctx.tz))),
            ("Run ID", f'<span class="aw-mono">{esc(bundle.run_id or "—")}</span>'),
            (
                "Stored samples",
                f"{len(bundle.shap_samples)} SHAP, {len(bundle.dependence)} dependence",
            ),
        ]
        html(kv_list(rows))
        st.caption(
            "Explanations are pre-computed by the training pipeline and displayed as stored "
            "artifacts. The dashboard never computes SHAP."
        )


if __name__ == "__main__":
    render()
