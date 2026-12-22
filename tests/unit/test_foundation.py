import io
import json
import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentweather.core.config import POLICIES, load_policies
from agentweather.core.exceptions import ConfigurationError, MissingCredentialsError
from agentweather.core.logging import configure_logging
from agentweather.core.settings import Settings
from agentweather.storage.feature_groups import FEATURE_GROUPS

ROOT = Path(__file__).resolve().parents[2]


def test_settings_default_without_live_credentials(monkeypatch):
    for key in ("DEFAULT_CITY_NAME", "MAX_ACTIVE_CITIES", "FORECAST_HORIZON_HOURS", "LLM_ENABLED"):
        monkeypatch.delenv(key, raising=False)
    settings = Settings(_env_file=ROOT / ".env.example")
    assert settings.default_city_name == "Lahore"
    assert settings.max_active_cities == 3
    assert settings.forecast_horizon_hours == 24
    assert settings.llm_enabled is False


def test_settings_environment_override(monkeypatch):
    monkeypatch.setenv("MAX_ACTIVE_CITIES", "5")
    assert Settings(_env_file=None).max_active_cities == 5


def test_invalid_timezone():
    with pytest.raises(ValidationError, match="IANA timezone"):
        Settings(_env_file=None, default_city_timezone="Invalid/Zone")


def test_invalid_horizon():
    with pytest.raises(ValidationError, match="24"):
        Settings(_env_file=None, forecast_horizon_hours=12)


def test_credentials_are_checked_at_live_io_boundary():
    settings = Settings(_env_file=None, groq_api_key="", llm_enabled=True)
    with pytest.raises(MissingCredentialsError, match="GROQ_API_KEY"):
        settings.require_credentials("groq")


def test_secrets_are_masked():
    settings = Settings(_env_file=None, groq_api_key="test-secret")
    settings.require_credentials("groq")
    assert "test-secret" not in repr(settings)
    assert "test-secret" not in settings.model_dump_json()


def test_policies_parse():
    policies = load_policies(ROOT / "configs")
    assert tuple(policies) == POLICIES
    assert len({rule["category"] for rule in policies["alert_rules"]["rules"].values()}) == 6


def test_invalid_policy(tmp_path):
    (tmp_path / "cities.yaml").write_text("schema_version: true", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="versioned mapping"):
        load_policies(tmp_path)


def test_json_logging():
    stream = io.StringIO()
    logger = logging.getLogger("agentweather")
    handlers, level, propagate = logger.handlers[:], logger.level, logger.propagate
    try:
        configure_logging(stream=stream)
        logging.getLogger("agentweather.test").info(
            "ready", extra={"city_id": "lahore-pk", "status": "completed", "payload": "omitted"}
        )
    finally:
        logger.handlers[:] = handlers
        logger.setLevel(level)
        logger.propagate = propagate
    payload = json.loads(stream.getvalue())
    assert payload["timestamp"].endswith("+00:00")
    assert payload["city_id"] == "lahore-pk"
    assert payload["status"] == "completed"
    assert "payload" not in payload


def test_feature_group_specs_have_unique_city_scoped_keys():
    assert len({group.name for group in FEATURE_GROUPS}) == len(FEATURE_GROUPS) == 18
    assert all(group.primary_key[0] == "city_id" and group.version == 1 for group in FEATURE_GROUPS)
