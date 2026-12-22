"""Run a bounded private weather intelligence request."""

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

from agentweather.agents.contracts import Request, SourceTerms
from agentweather.agents.policy import load_risk_policy
from agentweather.agents.workflow import Source, WeatherWorkflow
from agentweather.core.exceptions import MissingCredentialsError
from agentweather.core.http import ErrorCategory, JsonTransport, ProviderError
from agentweather.core.logging import run_logged
from agentweather.core.settings import Settings
from agentweather.data.backfill import read_historical_policy
from agentweather.data.sources.aqicn import AQICN
from agentweather.data.sources.openweather import OpenWeather
from agentweather.llm.groq import GroqGenerator
from agentweather.models.inference import FAMILIES, LocalReferenceModels, ReferenceInference
from agentweather.monitoring.ledger import LocalLedger


def _with_credentials(settings, provider, fetch):
    def call(city):
        try:
            settings.require_credentials(provider)
        except MissingCredentialsError:
            raise ProviderError(ErrorCategory.AUTHENTICATION) from None
        return fetch(city)

    return call


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default="lahore")
    parser.add_argument("--request-id", default="manual-weather-review")
    parser.add_argument(
        "--monitor-local", action="store_true", help="Save metadata-only Phase 06 telemetry"
    )
    parser.add_argument("--replay-origin", type=datetime.fromisoformat)
    parser.add_argument("--candidate", default="lstm", choices=FAMILIES)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--report-sha256")
    parser.add_argument("--dataset-manifest", type=Path)
    parser.add_argument("--dataset-sha256")
    parser.add_argument(
        "--private-openweather",
        action="store_true",
        help="Operator confirms entitled private Free use and required attribution",
    )
    parser.add_argument(
        "--aqicn-private-attribution",
        help="Confirm private entitlement and supply verified WAQI and originating EPA credit",
    )
    parser.add_argument(
        "--groq-free",
        action="store_true",
        help="Operator confirms available Free quota; one wording request",
    )
    args = parser.parse_args()
    if args.replay_origin and (
        args.private_openweather or args.aqicn_private_attribution or args.groq_free
    ):
        parser.error("replay never uses a live provider or Groq")
    config = Path("configs")
    (location,) = read_historical_policy(config).select_cities([args.city])
    city = location.as_city()
    replay = None
    if args.replay_origin:
        if not all(
            (args.inventory, args.report_sha256, args.dataset_manifest, args.dataset_sha256)
        ):
            parser.error("replay requires both trusted manifests and SHA-256 pins")
        inventory = LocalReferenceModels(
            args.inventory,
            report_sha256=args.report_sha256,
            city_id=city.city_id,
        )
        engine = ReferenceInference(
            inventory,
            family=args.candidate,
            timezone=city.timezone,
            dataset_manifest=args.dataset_manifest,
            dataset_manifest_sha256=args.dataset_sha256,
        )

        def replay(origin, city_id):
            return engine.predict(origin, city_id=city_id)

    settings = Settings()
    with httpx.Client() as client:
        transport = JsonTransport(
            client, timeout=min(settings.provider_timeout_seconds, 5), attempts=2, max_wait=2
        )
        sources = []
        if args.private_openweather:
            openweather = OpenWeather(transport, settings.openweather_api_key.get_secret_value())
            terms = SourceTerms(
                provider="openweather",
                license_url="https://openweathermap.org/faq",
                attribution="OpenWeather (see linked attribution requirements)",
            )
            sources.extend(
                Source(terms, _with_credentials(settings, "openweather", fetch))
                for fetch in (
                    lambda city: [openweather.current_weather(city)],
                    openweather.forecast,
                    openweather.pollution,
                )
            )
        if args.aqicn_private_attribution:
            aqicn = AQICN(
                transport,
                settings.aqicn_api_token.get_secret_value(),
                max_distance_km=settings.aqicn_max_distance_km,
                max_age=timedelta(hours=settings.aqicn_max_age_hours),
            )
            terms = SourceTerms(
                provider="aqicn",
                license_url="https://aqicn.org/api/tos/",
                attribution=args.aqicn_private_attribution,
            )
            sources.append(
                Source(
                    terms,
                    _with_credentials(
                        settings,
                        "aqicn",
                        lambda city: [aqicn.coordinate_feed(city, as_of=datetime.now(UTC))],
                    ),
                )
            )
        wording = None
        if args.groq_free:
            generator = GroqGenerator(settings, transport, max_requests=1)

            def wording(instructions, input_text):
                return generator.generate_with_metadata(
                    instructions=instructions, input_text=input_text
                )

        workflow = WeatherWorkflow(
            resolve_city=lambda key: city if key == city.city_id else None,
            policy=load_risk_policy(config),
            sources=tuple(sources),
            replay=replay,
            wording=wording,
            telemetry=LocalLedger(Path("artifacts/phase06/executions.sqlite3")).append
            if args.monitor_local
            else None,
        )
        request = Request(
            request_id=args.request_id,
            city_id=city.city_id,
            requested_at=datetime.now(UTC),
            mode="replay" if args.replay_origin else "live",
            replay_origin=args.replay_origin,
        )
        print(workflow.invoke(request).model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_logged(main))
