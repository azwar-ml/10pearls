"""Environment settings with explicit credential checks at integration boundaries."""

from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from agentweather.core.constants import FORECAST_HORIZON_HOURS
from agentweather.core.exceptions import MissingCredentialsError

Integration = Literal["openweather", "aqicn", "hopsworks", "groq"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True
    )

    app_env: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_to_file: bool = True
    log_directory: Path = Path("logs")
    log_max_bytes: int = Field(default=2_000_000, ge=512, le=20_000_000)
    log_backups: int = Field(default=5, ge=1, le=20)
    dashboard_ledger_path: Path = Path("artifacts/phase06/executions.sqlite3")
    dashboard_review_root: Path = Path("artifacts/system-audit")
    dashboard_artifact_root: Path = Path("artifacts")
    default_city_name: str = Field(default="Lahore", min_length=1)
    default_city_country: str = Field(default="PK", pattern=r"^[A-Z]{2}$")
    default_city_latitude: float = Field(default=31.5204, ge=-90, le=90)
    default_city_longitude: float = Field(default=74.3587, ge=-180, le=180)
    default_city_timezone: str = "Asia/Karachi"
    max_active_cities: int = Field(default=3, ge=1)
    provider_timeout_seconds: float = Field(default=10, gt=0, le=30)
    aqicn_max_distance_km: float = Field(default=50, gt=0, le=250)
    aqicn_max_age_hours: float = Field(default=6, gt=0, le=48)
    private_openweather_snapshot_approved: bool = False

    openweather_api_key: SecretStr = SecretStr("")
    aqicn_api_token: SecretStr = SecretStr("")
    hopsworks_api_key: SecretStr = SecretStr("")
    hopsworks_project: str = ""
    hopsworks_host: str = ""

    llm_enabled: bool = False
    llm_provider: str = Field(default="groq", min_length=1)
    groq_api_key: SecretStr = SecretStr("")
    groq_model: str = Field(default="openai/gpt-oss-20b", min_length=1)

    forecast_horizon_hours: int = Field(
        default=FORECAST_HORIZON_HOURS, ge=FORECAST_HORIZON_HOURS, le=FORECAST_HORIZON_HOURS
    )
    github_repository: str = Field(default="azwar-ml/10pearls", pattern=r"^[\w.-]+/[\w.-]+$")

    @field_validator("default_city_timezone")
    @classmethod
    def check_timezone(cls, value: str) -> str:
        return validate_timezone(value)

    def require_credentials(self, integration: Integration) -> None:
        fields = {
            "openweather": ("openweather_api_key",),
            "aqicn": ("aqicn_api_token",),
            "hopsworks": ("hopsworks_api_key", "hopsworks_project", "hopsworks_host"),
            "groq": ("groq_api_key",),
        }
        missing = []
        for field in fields[integration]:
            value = getattr(self, field)
            if isinstance(value, SecretStr):
                value = value.get_secret_value()
            if not value.strip():
                missing.append(field.upper())
        if missing:
            names = ", ".join(missing)
            raise MissingCredentialsError(f"{integration} requires {names}")


def validate_timezone(value: str) -> str:
    """Validate against the IANA timezone database."""
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError("expected an available IANA timezone") from exc
    return value
