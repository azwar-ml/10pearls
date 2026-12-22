import io
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from agentweather.agents.contracts import Response
from agentweather.core.http import JsonTransport, ProviderError
from agentweather.core.logging import configure_logging, log_context


@pytest.fixture
def diagnostics():
    logger = logging.getLogger("agentweather")
    before = logger.handlers[:], logger.level, logger.propagate
    stream = io.StringIO()
    try:
        yield stream
    finally:
        for handler in logger.handlers:
            handler.close()
        logger.handlers, logger.level, logger.propagate = before


def test_rotating_diagnostics_and_no_duplicate_handlers(tmp_path, diagnostics):
    for _ in range(2):
        configure_logging(stream=diagnostics, directory=tmp_path, max_bytes=512, backups=2)
    logger = logging.getLogger("agentweather.test")
    assert not (tmp_path / "agentweather.jsonl").exists()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: logger.info("application_completed"), range(20)))
    assert len(diagnostics.getvalue().splitlines()) == 20
    files = list(tmp_path.glob("agentweather.jsonl*"))
    logs = [path for path in files if path.suffix != ".lock"]
    assert len(logs) == 3
    assert all(0 < path.stat().st_size <= 512 for path in logs)
    for path in logs:
        assert all(
            json.loads(line)["event"] == "application_completed"
            for line in path.read_text(encoding="utf-8").splitlines()
        )


def test_provider_failure_filters_url_exception_and_arbitrary_fields(diagnostics):
    configure_logging(stream=diagnostics)
    secret = "example-secret-not-a-real-credential"
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(429))) as client:
        transport = JsonTransport(client, attempts=1)
        with log_context("a" * 32), pytest.raises(ProviderError):
            transport.request(
                "GET", f"https://example.invalid/?key={secret}", endpoint="openweather.weather"
            )
    logger = logging.getLogger("agentweather.test")
    try:
        raise ValueError(secret)
    except ValueError:
        logger.exception("payload %s", secret, extra={"outcome": {"provider_payload": secret}})
    output = diagnostics.getvalue()
    assert secret not in output and "example.invalid" not in output and "Traceback" not in output
    event, _ = map(json.loads, output.splitlines())
    assert event["level"] == "WARNING"
    assert (event["event"], event["provider"], event["failure_code"]) == (
        "provider_request",
        "openweather",
        "rate_limit",
    )
    assert event["attempt"] == 1 and event["correlation_id"] == "a" * 32


def test_weather_response_rejects_reserved_fixture_id():
    path = Path("docs/contracts/weather-response-v1.examples.json")
    sample = json.loads(path.read_text(encoding="utf-8"))["examples"]["successful_execution"]
    synthetic = "phase02b-synthetic-lahore"
    sample["city"]["city_id"] = synthetic
    for item in sample["observations"] + sample["external_forecasts"]:
        item["city_id"] = synthetic
    with pytest.raises(ValidationError, match="reserved fixture city"):
        Response.model_validate(sample)
