"""Publish scoped EDA from approved local historical staging and a dataset bundle."""

import argparse
import json
from datetime import UTC, date, datetime
from html import escape
from pathlib import Path

from agentweather.core.logging import run_logged
from agentweather.data.historical_eda import feature_target_summary, historical_summary


def write_charts(summary: dict, output: Path) -> list[str]:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    series = summary["series"]
    if not series:
        return []
    timeline = go.Figure(layout={"title": "Historical reference values"})
    availability = go.Figure(layout={"title": "Observed reference availability"})
    distribution = go.Figure(layout={"title": "Reference distributions"})
    patterns = make_subplots(
        rows=2, cols=2, subplot_titles=("Local hour", "Day", "Month", "Season")
    )
    rolling = make_subplots(rows=2, cols=1, subplot_titles=("Rolling mean", "Rolling deviation"))
    diagnostics = make_subplots(rows=2, cols=1, subplot_titles=("Autocorrelation", "PACF"))
    wind = go.Figure(layout={"title": "Wind direction rose"})
    for index, item in enumerate(series.values()):
        name = f"{item['metric']} · {item['provider']} · {item['source_ref']}"
        visible = True if index == 0 else "legendonly"
        timeline.add_scatter(
            x=item["hours"],
            y=item["values"],
            mode="lines",
            name=name,
            visible=visible,
            connectgaps=False,
        )
        availability.add_bar(x=[name], y=[100 - item["missing_pct"]], name=name, showlegend=False)
        if "wind_rose" in item:
            rose = item["wind_rose"]
            wind.add_barpolar(theta=list(rose), r=list(rose.values()), name=name)
        histogram = item["distribution"]
        edges = histogram["edges"]
        distribution.add_bar(
            x=[(left + right) / 2 for left, right in zip(edges[:-1], edges[1:], strict=True)],
            y=histogram["counts"],
            name=name,
            visible=visible,
        )
        for slot, (_, values) in enumerate(item["patterns"].items()):
            patterns.add_trace(
                go.Scatter(
                    x=[p["period"] for p in values],
                    y=[p["mean"] for p in values],
                    mode="lines+markers",
                    name=name,
                    showlegend=slot == 0,
                    visible=visible,
                    legendgroup=name,
                ),
                row=slot // 2 + 1,
                col=slot % 2 + 1,
            )
        for component, data in item["diagnostics"].items():
            trace = f"{name} · {component}"
            for row, field in enumerate(("autocorrelation", "partial_autocorrelation"), 1):
                values = data[field]
                diagnostics.add_trace(
                    go.Scatter(
                        x=[p["lag_hours"] for p in values],
                        y=[p["correlation"] for p in values],
                        mode="lines+markers",
                        name=trace,
                        showlegend=row == 1,
                        legendgroup=trace,
                        visible=visible,
                    ),
                    row=row,
                    col=1,
                )
            for row, field in enumerate(("mean", "std"), 1):
                rolling.add_trace(
                    go.Scatter(
                        x=item["hours"],
                        y=data["rolling_24h"][field],
                        name=trace,
                        showlegend=row == 1,
                        legendgroup=trace,
                        visible=visible,
                    ),
                    row=row,
                    col=1,
                )
    availability.update_yaxes(title="Available hours (%)", range=[0, 100])
    names = list(series)
    labels = [f"{series[name]['metric']} · {series[name]['provider']}" for name in names]
    pairs = summary["same_hour_correlation"]
    correlation = go.Figure(
        data=[
            go.Heatmap(
                x=labels,
                y=labels,
                z=[
                    [
                        1 if a == b else pairs.get(a, {}).get(b, pairs.get(b, {}).get(a))
                        for b in names
                    ]
                    for a in names
                ],
                zmin=-1,
                zmax=1,
                zmid=0,
                colorscale="RdBu",
            )
        ],
        layout={"title": "Same-hour reference correlations"},
    )
    figures = {
        "reference_history": timeline,
        "reference_availability": availability,
        "reference_distributions": distribution,
        "local_seasonality": patterns,
        "rolling_24h": rolling,
        "acf_pacf": diagnostics,
        "reference_correlations": correlation,
    }
    if wind.data:
        figures["wind_rose"] = wind
    relationships = summary.get("feature_target_correlations", {}).get("outputs", {})
    feature_rows = []
    for output_name, item in relationships.items():
        for component, values in item["correlations"].items():
            label = output_name if component == "value" else f"{output_name} · {component}"
            candidates = sorted(
                ((name, score) for name, score in values.items() if score is not None),
                key=lambda pair: (-abs(pair[1]), pair[0]),
            )[:5]
            feature_rows.extend((label, name, score) for name, score in candidates)
    if feature_rows:
        relationship_chart = go.Figure(layout={"title": "+24h feature and reference correlations"})
        for label in dict.fromkeys(row[0] for row in feature_rows):
            points = [(name, score) for target, name, score in feature_rows if target == label]
            relationship_chart.add_bar(
                name=label,
                y=[name for name, _ in points],
                x=[score for _, score in points],
                orientation="h",
            )
        relationship_chart.update_xaxes(title="Pearson correlation", range=[-1, 1])
        figures["feature_target_correlations"] = relationship_chart
    sections = []
    for key, figure in figures.items():
        figure.update_layout(template="plotly_white", margin={"t": 55, "b": 55, "l": 65, "r": 30})
        figure.update_xaxes(automargin=True)
        figure.update_yaxes(automargin=True)
        sections.append(
            figure.to_html(
                full_html=False,
                include_plotlyjs=not sections,
                div_id=key,
                config={"responsive": True},
            )
        )
    provenance = ", ".join(
        f"{item['provider']} {item['source_ref']} ({item['source_kind']})"
        for item in summary["provenance"]
    )
    metadata = escape(
        f"{summary['city_id']} · {summary['start']} to {summary['end_exclusive']} "
        f"(exclusive) · {provenance}"
    )
    output.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>AgentWeather EDA</title>'
        "<body><h1>AgentWeather historical reference analysis</h1>"
        f"<p>{metadata}</p>" + "".join(sections) + "</body></html>",
        encoding="utf-8",
    )
    return list(figures)


def main() -> int:
    from agentweather.data.backfill import load_staged, read_stage_metadata

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--city-id", required=True)
    parser.add_argument("--timezone", help="Optional check against the stage city timezone")
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat, help="Exclusive UTC date")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bundle", type=Path, help="Optional versioned training export")
    parser.add_argument("--latitude", type=float)
    parser.add_argument("--longitude", type=float)
    parser.add_argument("--rain-threshold", type=float, default=0.1)
    args = parser.parse_args()
    if (args.latitude is None) != (args.longitude is None):
        parser.error("latitude and longitude must be supplied together")
    if not args.output.resolve().is_relative_to(Path("artifacts").resolve()):
        parser.error("EDA output must be in the ignored artifacts directory")
    try:
        stage = read_stage_metadata(args.staging, args.city_id)
        city = stage.city
        coordinates = city.latitude, city.longitude
        if (
            args.timezone is not None
            and args.timezone != city.timezone
            or args.latitude is not None
            and (args.latitude, args.longitude) != coordinates
        ):
            raise ValueError("EDA location differs from staged provenance")
        records = load_staged(args.staging, args.city_id)
        summary = historical_summary(
            records,
            city_id=args.city_id,
            timezone=city.timezone,
            start=datetime.combine(args.start, datetime.min.time(), UTC),
            end=datetime.combine(args.end, datetime.min.time(), UTC),
            dataset_version=args.dataset_version,
            data_class=stage.data_class,
            rain_threshold=args.rain_threshold,
            coordinates=coordinates,
        )
        if args.bundle:
            summary["feature_target_correlations"] = feature_target_summary(
                args.bundle,
                city_id=args.city_id,
                dataset_version=args.dataset_version,
            )
        args.output.mkdir(parents=True, exist_ok=True)
        summary["chart_sections"] = write_charts(summary, args.output / "charts.html")
        (args.output / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"EDA failed ({type(exc).__name__}).\n")
    print(
        json.dumps(
            {
                "city_id": summary["city_id"],
                "series_count": len(summary["series"]),
                "missing_outputs": summary["missing_outputs"],
                "chart_sections": summary["chart_sections"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_logged(main))
