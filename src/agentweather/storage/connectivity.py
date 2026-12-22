"""Child-process Hopsworks SDK check. Only read operations are used."""

import contextlib
import json
import logging
import os
import re
import sys
import traceback
import warnings
from pathlib import Path

from agentweather.core.settings import Settings


def check(settings: Settings) -> dict:
    import hopsworks
    from hopsworks_common.client import _get_connection
    from hopsworks_common.client.exceptions import RestAPIError

    capabilities = []
    stage = "login"
    with warnings.catch_warnings(), contextlib.redirect_stdout(sys.stderr):
        warnings.simplefilter("ignore")
        try:
            project = hopsworks.login(
                host=settings.hopsworks_host,
                port=443,
                project=settings.hopsworks_project,
                api_key_value=settings.hopsworks_api_key.get_secret_value(),
                hostname_verification=True,
                engine="training",
            )
            capabilities.append("authentication")
            if project.name != settings.hopsworks_project:
                return {"capabilities": capabilities, "error": "project_mismatch"}
            capabilities.append("project_identity")
            stage = "feature_store"
            project.get_feature_store()
            capabilities.append("feature_store_metadata")
            stage = "model_registry"
            project.get_model_registry().get_models("agentweather_phase01_connectivity_probe")
            capabilities.append("model_registry_metadata")
            stage = "backend_version"
            version = re.match(r"\d+\.\d+(?:\.\d+)?", _get_connection().backend_version or "")
            if version is None:
                return {"capabilities": capabilities, "error": "backend_version_unavailable"}
            versions = {"sdk_version": hopsworks.__version__, "backend_version": version[0]}
            if version[0].split(".")[:2] != hopsworks.__version__.split(".")[:2]:
                return {"capabilities": capabilities, "error": "sdk_version_mismatch", **versions}
            return {
                "capabilities": [*capabilities, "sdk_major_minor_match"],
                "error": None,
                **versions,
            }
        except RestAPIError as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            error = {401: "authentication", 403: "permission_denied"}.get(status, "sdk_api_error")
            return _failure(exc, stage, capabilities, error, status)
        except Exception as exc:
            return _failure(exc, stage, capabilities)
        finally:
            with contextlib.suppress(Exception):
                hopsworks.logout()


def _failure(
    exc: Exception,
    stage: str,
    capabilities: list[str],
    error: str = "sdk_error",
    http_status: int | None = None,
) -> dict:
    # SDK error messages, request URLs, frame source and locals may contain credentials.
    frames = [
        {"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
        for frame in traceback.extract_tb(exc.__traceback__)
    ]
    diagnostic = {"stage": stage, "exception": type(exc).__name__, "traceback": frames}
    if http_status is not None:
        diagnostic["http_status"] = http_status
    return {"capabilities": capabilities, "error": error, "diagnostic": diagnostic}


def main() -> None:
    os.environ["ENABLE_HOPSWORKS_USAGE"] = "false"
    os.environ["HOPSWORKS_HOSTNAME_VERIFICATION"] = "true"
    os.environ["HOPSWORKS_PORT"] = "443"
    logging.disable(logging.CRITICAL)
    from agentweather.data.connectivity import local_settings

    try:
        settings = local_settings()
        settings.require_credentials("hopsworks")
        with contextlib.redirect_stdout(sys.stderr):
            result = check(settings)
    except Exception as exc:
        result = _failure(exc, "sdk_initialization", [])
    print(json.dumps(result))


if __name__ == "__main__":
    main()
