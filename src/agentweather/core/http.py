"""Bounded JSON transport. Log only controlled endpoint labels and outcomes."""

import logging
import random
import time
from collections.abc import Mapping
from contextvars import ContextVar
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from enum import StrEnum

import httpx

from agentweather.core.exceptions import AgentWeatherError

logger = logging.getLogger(__name__)
_provider_request = ContextVar("provider_request", default=False)


class _SuppressTransportLogs(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not _provider_request.get()


_transport_filter = _SuppressTransportLogs()


class ErrorCategory(StrEnum):
    AUTHENTICATION = "authentication"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    NETWORK = "network"
    UNAVAILABLE = "unavailable"
    INVALID_REQUEST = "invalid_request"
    INVALID_RESPONSE = "invalid_response"
    SERVER = "server"
    BUDGET = "budget"


class ProviderError(AgentWeatherError):
    def __init__(self, category: ErrorCategory):
        self.category = category
        super().__init__(category.value)


def invalid_response() -> ProviderError:
    return ProviderError(ErrorCategory.INVALID_RESPONSE)


class JsonTransport:
    def __init__(
        self,
        client: httpx.Client,
        *,
        timeout: float = 10,
        attempts: int = 3,
        backoff: float = 1,
        max_wait: float = 10,
    ):
        if timeout <= 0 or attempts < 1 or backoff <= 0 or max_wait < 0:
            raise ValueError("invalid HTTP policy")
        self.client = client
        self.timeout = timeout
        self.attempts = attempts
        self.backoff = backoff
        self.max_wait = max_wait
        for name in (
            "httpx",
            "httpcore.connection",
            "httpcore.http11",
            "httpcore.http2",
            "httpcore.proxy",
            "httpcore.socks",
            "httpcore.connection_pool",
        ):
            logging.getLogger(name).addFilter(_transport_filter)

    def request(
        self,
        method: str,
        url: str,
        *,
        endpoint: str,
        params: Mapping | None = None,
        headers: Mapping | None = None,
        body: dict | None = None,
        retry: bool = True,
    ):
        for attempt in range(self.attempts if retry else 1):
            started = time.monotonic()
            delay = 0.0
            try:
                token = _provider_request.set(True)
                try:
                    response = self.client.request(
                        method,
                        url,
                        params=params,
                        headers=headers,
                        json=body,
                        timeout=self.timeout,
                        follow_redirects=False,
                    )
                finally:
                    _provider_request.reset(token)
            except httpx.TimeoutException:
                category = ErrorCategory.TIMEOUT
            except httpx.RequestError:
                category = ErrorCategory.NETWORK
            else:
                category = _category(response.status_code)
                if category is None:
                    try:
                        result = response.json()
                    except (ValueError, UnicodeError):
                        category = ErrorCategory.INVALID_RESPONSE
                    else:
                        _log(endpoint, "ok", started, attempt + 1)
                        return result
                delay = _retry_after(response.headers.get("Retry-After"))
            _log(endpoint, category.value, started, attempt + 1)
            transient = category in {
                ErrorCategory.RATE_LIMIT,
                ErrorCategory.TIMEOUT,
                ErrorCategory.NETWORK,
                ErrorCategory.SERVER,
            }
            if not retry or not transient or attempt + 1 == self.attempts or delay > self.max_wait:
                raise ProviderError(category)
            jitter = random.uniform(0, self.backoff)
            time.sleep(min(self.max_wait, max(delay, self.backoff * 2**attempt + jitter)))
        raise AssertionError("unreachable")


def _category(status: int) -> ErrorCategory | None:
    if 200 <= status < 300:
        return None
    if status in (401, 403):
        return ErrorCategory.AUTHENTICATION
    if status == 429:
        return ErrorCategory.RATE_LIMIT
    if status >= 500:
        return ErrorCategory.SERVER
    if status == 404:
        return ErrorCategory.UNAVAILABLE
    return ErrorCategory.INVALID_REQUEST


def _retry_after(value: str | None) -> float:
    if not value:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        try:
            return max(0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0


def _log(endpoint: str, outcome: str, started: float, attempt: int) -> None:
    logger.log(
        logging.INFO if outcome == "ok" else logging.WARNING,
        "provider_request",
        extra={
            "duration_ms": (time.monotonic() - started) * 1000,
            "attempt": attempt,
            "provider": endpoint.partition(".")[0],
            "status": "ok" if outcome == "ok" else "failed",
            "failure_code": outcome,
        },
    )
