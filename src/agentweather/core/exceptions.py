"""Application errors raised at component boundaries."""


class AgentWeatherError(Exception):
    """Base application error."""


class ConfigurationError(AgentWeatherError):
    """Invalid application configuration."""


class MissingCredentialsError(ConfigurationError):
    """Credentials required by a requested live operation are missing."""


class DataUnavailableError(AgentWeatherError):
    """The requested city, metric, or time has insufficient usable data."""
