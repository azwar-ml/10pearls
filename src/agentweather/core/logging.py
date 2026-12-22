"""Structured, bounded diagnostics for supervised AgentWeather entry points."""

import json
import logging
import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from math import isfinite
from os import name as os_name
from pathlib import Path
from threading import RLock
from time import perf_counter, sleep
from typing import TextIO
from uuid import uuid4

_CONFIG_LOCK = RLock()
_CORRELATION = ContextVar("agentweather_correlation", default=None)
_IDENTITY = re.compile(r"(?:ow-[a-f0-9]{24}|[a-f0-9]{16,64}|lahore-pk)")
_STATUS = frozenset(
    {
        "ok",
        "available",
        "partial",
        "unavailable",
        "experimental",
        "success",
        "failed",
        "completed",
        "skipped",
        "started",
        "stable",
        "drift",
        "insufficient_data",
    }
)
_FAILURES = frozenset(
    {
        "authentication",
        "rate_limit",
        "timeout",
        "network",
        "unavailable",
        "invalid_request",
        "invalid_response",
        "server",
        "budget",
        "audit_failed",
        "execution_failed",
        "storage_or_contract",
        "policy_disabled",
        "io_or_validation",
        "candidate_rejected",
        "private_source_policy_disabled",
        "city_unavailable",
        "reference_unavailable",
        "reference_rejected",
        "future_request",
        "adapter_failed",
    }
)
_STAGES = frozenset(
    {"supervisor", "acquire", "quality", "forecast", "verify", "alert", "drift", "report"}
)
_PROVIDERS = frozenset({"openweather", "aqicn", "open_meteo", "groq"})
_EVENTS = frozenset(
    {
        "ready",
        "application_started",
        "application_completed",
        "application_failed",
        "provider_request",
        "pipeline_started",
        "pipeline_completed",
        "pipeline_failed",
        "features_completed",
        "inference_completed",
        "agent_stage",
        "agent_completed",
        "agent_execution_failed",
        "agent_telemetry_unavailable",
        "ingestion_telemetry_unavailable",
        "monitoring_completed",
        "explainability_completed",
        "backfill_completed",
        "eda_completed",
    }
)
_NUMBERS = (
    "duration_ms",
    "attempt",
    "received",
    "accepted",
    "rejected",
    "feature_rows",
    "target_rows",
    "forecast_points",
    "window_rows",
    "stage_count",
)


class JsonFormatter(logging.Formatter):
    """Serialize the application log event and allowlisted context."""

    def format(self, record: logging.LogRecord) -> str:
        message = (
            record.msg
            if isinstance(record.msg, str) and record.msg in _EVENTS
            else "application_event"
        )
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
            "event": message,
        }
        for key in ("city_id", "run_id", "execution_id", "correlation_id"):
            value = getattr(record, key, _CORRELATION.get() if key == "correlation_id" else None)
            if isinstance(value, str) and _IDENTITY.fullmatch(value):
                payload[key] = value
        for key, allowed in (
            ("status", _STATUS),
            ("failure_code", _FAILURES),
            ("stage", _STAGES),
            ("provider", _PROVIDERS),
        ):
            value = getattr(record, key, None)
            if isinstance(value, str) and value in allowed:
                payload[key] = value
        for key in _NUMBERS:
            value = getattr(record, key, None)
            if type(value) in (int, float) and 0 <= value <= 1e12 and isfinite(value):
                payload[key] = value
        return json.dumps(payload, allow_nan=False)


@contextmanager
def _process_lock(path: Path):
    with path.open("a+b") as handle:
        handle.seek(0)
        if os_name == "nt":
            import msvcrt

            for attempt in range(5):
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    sleep(0.01)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


class RotatingDiagnostics(RotatingFileHandler):
    """Coordinate short file writes and rotation across processes."""

    def emit(self, record):
        try:
            with _process_lock(Path(self.baseFilename + ".lock")):
                try:
                    super().emit(record)
                finally:
                    if self.stream is not None:
                        self.stream.close()
                        self.stream = None
        except OSError:
            self.handleError(record)

    def handleError(self, record):
        # The console handler already emitted a sanitized copy. Never print a record traceback.
        return None


def configure_logging(
    level: str = "INFO",
    *,
    stream: TextIO | None = None,
    directory: Path | None = None,
    max_bytes: int = 2_000_000,
    backups: int = 5,
) -> None:
    """Set application logging without changing the host application's root logger."""
    logger = logging.getLogger("agentweather")
    with _CONFIG_LOCK:
        handlers = [logging.StreamHandler(stream)]
        if directory is not None:
            if max_bytes < 512 or not 1 <= backups <= 20:
                raise ValueError("invalid rotation settings")
            try:
                directory.mkdir(parents=True, exist_ok=True)
                handlers.append(
                    RotatingDiagnostics(
                        directory / "agentweather.jsonl",
                        maxBytes=max_bytes,
                        backupCount=backups,
                        encoding="utf-8",
                        delay=True,
                    )
                )
            except OSError:
                handlers[0].setFormatter(JsonFormatter())
                record = logger.makeRecord(
                    logger.name,
                    logging.WARNING,
                    __file__,
                    0,
                    "application_failed",
                    (),
                    None,
                    extra={"failure_code": "io_or_validation"},
                )
                handlers[0].handle(record)
        for handler in handlers:
            handler.setFormatter(JsonFormatter())
        previous = logger.handlers
        logger.handlers = handlers
        logger.setLevel(level)
        logger.propagate = False
        for handler in previous:
            handler.close()


def configure_cli_logging(settings) -> None:
    configure_logging(
        settings.log_level,
        directory=settings.log_directory if settings.log_to_file else None,
        max_bytes=settings.log_max_bytes,
        backups=settings.log_backups,
    )


@contextmanager
def log_context(correlation_id: str):
    token = _CORRELATION.set(correlation_id)
    try:
        yield
    finally:
        _CORRELATION.reset(token)


def run_logged(main):
    """Log CLI boundaries while leaving output and exit semantics to the command."""
    from agentweather.core.settings import Settings

    configure_cli_logging(Settings())
    logger = logging.getLogger("agentweather.cli")
    started = perf_counter()
    with log_context(uuid4().hex):
        logger.info("application_started", extra={"status": "started"})
        try:
            result = main()
        except SystemExit as exc:
            if exc.code:
                logger.warning("application_failed", extra={"failure_code": "io_or_validation"})
            raise
        except Exception:
            logger.error("application_failed", extra={"failure_code": "execution_failed"})
            # Unhandled exceptions may contain provider text. Preserve a nonzero exit code.
            raise SystemExit("AgentWeather execution failed. See sanitized diagnostics.") from None
        logger.info(
            "application_completed",
            extra={
                "duration_ms": (perf_counter() - started) * 1000,
                "status": "ok" if result in (0, None) else "failed",
            },
        )
        return result
