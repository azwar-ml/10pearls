import sys
from types import ModuleType, SimpleNamespace

import pytest

from agentweather.core.settings import Settings
from agentweather.storage.connectivity import _failure, check


@pytest.mark.parametrize(
    "backend,error",
    [
        ("5.2.5", None),
        ("5.3.0", "sdk_version_mismatch"),
        (None, "backend_version_unavailable"),
    ],
)
def test_read_only_sdk_probe(monkeypatch, backend, error):
    events = []
    settings = Settings(
        _env_file=None,
        hopsworks_host="eu-west.cloud.hopsworks.ai",
        hopsworks_project="agentweather",
        hopsworks_api_key="test-only",
    )

    def get_models(name):
        assert name == "agentweather_phase01_connectivity_probe"
        events.append("models")
        return []

    def login(**kwargs):
        assert kwargs["hostname_verification"] is True
        assert kwargs["port"] == 443
        assert kwargs["engine"] == "training"
        assert kwargs["project"] == "agentweather"
        events.append("login")
        return SimpleNamespace(
            name="agentweather",
            get_feature_store=lambda: events.append("feature_store"),
            get_model_registry=lambda: SimpleNamespace(get_models=get_models),
        )

    sdk = ModuleType("hopsworks")
    sdk.__version__ = "5.2.5"
    sdk.login = login
    sdk.logout = lambda: events.append("logout")
    client = ModuleType("hopsworks_common.client")
    client._get_connection = lambda: SimpleNamespace(backend_version=backend)
    exceptions = ModuleType("hopsworks_common.client.exceptions")
    exceptions.RestAPIError = type("RestAPIError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "hopsworks", sdk)
    monkeypatch.setitem(sys.modules, "hopsworks_common.client", client)
    monkeypatch.setitem(sys.modules, "hopsworks_common.client.exceptions", exceptions)

    result = check(settings)
    assert events == ["login", "feature_store", "models", "logout"]
    assert result["error"] == error
    assert ("sdk_major_minor_match" in result["capabilities"]) == (error is None)


def test_sdk_diagnostics_exclude_exception_body():
    try:
        raise ValueError("private token in exception message")
    except ValueError as exc:
        result = _failure(exc, "login", [])
    assert result["diagnostic"]["exception"] == "ValueError"
    assert result["diagnostic"]["traceback"][-1]["function"] == (
        "test_sdk_diagnostics_exclude_exception_body"
    )
    assert "private token" not in str(result)
