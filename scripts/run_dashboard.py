"""Launch the stock dashboard on loopback with structured diagnostics."""

import logging
import os
import sys
from pathlib import Path

from pydantic import ValidationError
from pydantic_settings import SettingsError

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    from agentweather.core.logging import configure_cli_logging
    from agentweather.core.settings import Settings

    args = sys.argv[1:]
    check_only = args == ["--check"]
    if not check_only and any(
        arg.split("=", 1)[0]
        not in (
            "--server.address",
            "--server.port",
            "--server.headless",
            "--browser.gatherUsageStats",
        )
        or "=" not in arg
        for arg in args
    ):
        raise SystemExit("Use --check or --server.port=<number> with optional loopback address.")
    if any(
        arg.startswith("--server.address=") and arg != "--server.address=127.0.0.1" for arg in args
    ):
        raise SystemExit("The integration launcher binds to loopback only.")
    try:
        settings = Settings()
    except (SettingsError, ValidationError, OSError):
        raise SystemExit("AgentWeather settings are invalid.") from None
    if settings.app_env == "production":
        raise SystemExit("The private review launcher is disabled in production.")

    from dashboard.services.data_service import create_service

    # Factory construction and the city catalog are local in the stock service binding.
    service = create_service()
    if service.mode == "unavailable" or not service.list_cities():
        raise SystemExit("The configured private dashboard mode is unavailable.")
    if check_only:
        print(f"Private dashboard configuration is ready ({service.mode}).")
        return

    from streamlit.web import cli

    configure_cli_logging(settings)
    logger = logging.getLogger("agentweather.dashboard")
    logger.info(
        "application_started",
        extra={"status": "started"},
    )
    sys.argv = [
        "streamlit",
        "run",
        str(ROOT / "dashboard/app.py"),
        *args,
        "--server.address=127.0.0.1",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false",
    ]
    try:
        cli.main()
    except KeyboardInterrupt:
        logger.info("application_completed", extra={"status": "completed"})
    except SystemExit as exc:
        if exc.code in (0, None):
            logger.info("application_completed", extra={"status": "completed"})
        else:
            logger.error("application_failed", extra={"failure_code": "execution_failed"})
        raise
    else:
        logger.info("application_completed", extra={"status": "completed"})
    finally:
        logging.shutdown()


if __name__ == "__main__":
    main()
