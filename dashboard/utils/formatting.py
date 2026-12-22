"""Unit-aware value formatting and text sanitization for display."""

from __future__ import annotations

import html
import math
import re
from datetime import datetime, timedelta

from dashboard.services.contracts import AqiScale, Output

MISSING = "—"

OUTPUT_META: dict[Output, dict[str, str]] = {
    Output.AQI: {"label": "AQI", "unit": "", "icon": "airwave", "decimals": "0"},
    Output.TEMPERATURE: {
        "label": "Temperature",
        "unit": "°C",
        "icon": "thermostat",
        "decimals": "1",
    },
    Output.PRECIPITATION: {
        "label": "Precipitation",
        "unit": "mm",
        "icon": "water_drop",
        "decimals": "1",
    },
    Output.RAIN_PROBABILITY: {
        "label": "Rain probability",
        "unit": "%",
        "icon": "umbrella",
        "decimals": "0",
    },
    Output.HUMIDITY: {
        "label": "Humidity",
        "unit": "%",
        "icon": "humidity_percentage",
        "decimals": "0",
    },
    Output.UV: {"label": "UV index", "unit": "", "icon": "wb_sunny", "decimals": "1"},
    Output.WIND_SPEED: {"label": "Wind speed", "unit": "km/h", "icon": "air", "decimals": "0"},
    Output.WIND_DIRECTION: {
        "label": "Wind direction",
        "unit": "°",
        "icon": "explore",
        "decimals": "0",
    },
}

AQI_SCALE_LABEL: dict[AqiScale, str] = {
    AqiScale.US_EPA: "US EPA AQI",
    AqiScale.AQICN_REPORTED: "AQICN reported index",
    AqiScale.OPENWEATHER_1_TO_5: "OpenWeather category (1–5)",
}

OPENWEATHER_CATEGORY = {1: "Good", 2: "Fair", 3: "Moderate", 4: "Poor", 5: "Very poor"}

COMPASS = (
    "N",
    "NNE",
    "NE",
    "ENE",
    "E",
    "ESE",
    "SE",
    "SSE",
    "S",
    "SSW",
    "SW",
    "WSW",
    "W",
    "WNW",
    "NW",
    "NNW",
)

# "Authorization: Bearer <token>" / "Basic <creds>": redact scheme AND credential.
_AUTH_HEADER = re.compile(
    r"(?i)(authorization|proxy-authorization)\s*[=:]\s*(?:bearer|basic|token)?\s*[^\s&,;\"']+"
)

# Provider-style secret prefixes (e.g. sk-..., gsk_..., hf_...).
_BEARER = re.compile(r"(?i)\b(bearer)\s+[^\s&,;\"']+")
_TOKEN_PREFIX = re.compile(
    r"\b(?:sk|gsk|pk[-_](?:live|test)|rk|hf|ghp|xox[bp])[-_][A-Za-z0-9_\-]{6,}"
)

_SECRET_PATTERNS = [
    # Optional name prefix (OPENWEATHER_API_KEY, access_token), optional quotes around the
    # name and the value (JSON), and ``=``, ``:`` or URL-encoded ``%3D`` separators.
    re.compile(
        r"(?i)(?<![A-Za-z0-9])([\"']?)"
        r"((?:[A-Za-z0-9]+[_\-])*(?:x-api-key|api[_-]?key|apikey|key|appid|token|secret|password"
        r"|authorization))\1"
        r"\s*(?:[=:]|%3D)\s*"
        r"(?:\"[^\"]*\"|'[^']*'|[^\s&,;\"']+)"
    ),
    re.compile(r"(?i)https?://[^\s\"'<>]+"),
    re.compile(r"\b[A-Za-z0-9_\-]{32,}\b"),
]


def is_missing(value: float | None) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def fmt_number(value: float | None, decimals: int = 1) -> str:
    if is_missing(value):
        return MISSING
    return f"{value:,.{decimals}f}"


def fmt_output(output: Output, value: float | None, *, with_unit: bool = True) -> str:
    meta = OUTPUT_META[output]
    text = fmt_number(value, int(meta["decimals"]))
    if text == MISSING or not with_unit or not meta["unit"]:
        return text
    sep = "" if meta["unit"] in ("°C", "%", "°") else " "
    return f"{text}{sep}{meta['unit']}"


def fmt_aqi(value: float | None, scale: AqiScale | None) -> str:
    """Format AQI honouring its scale. OpenWeather 1–5 is a category, not a number."""
    if is_missing(value) or scale is None:
        return MISSING
    if scale == AqiScale.OPENWEATHER_1_TO_5:
        return f"Category {int(value)} · {OPENWEATHER_CATEGORY.get(int(value), 'Unknown')}"
    return f"{value:,.0f}"


def us_epa_category(aqi: float | None) -> tuple[str, str] | None:
    """US EPA AQI band and tone. Only valid for values on the US EPA scale."""
    if is_missing(aqi):
        return None
    aqi = math.floor(aqi + 0.5)  # The index is defined on whole numbers.
    bands = [
        (50, "Good", "success"),
        (100, "Moderate", "warning"),
        (150, "Unhealthy for sensitive groups", "warning"),
        (200, "Unhealthy", "critical"),
        (300, "Very unhealthy", "critical"),
    ]
    for upper, label, tone in bands:
        if aqi <= upper:
            return label, tone
    return "Hazardous", "critical"


def compass(deg: float | None) -> str:
    if is_missing(deg):
        return MISSING
    return COMPASS[int((deg % 360) / 22.5 + 0.5) % 16]


def fmt_wind(speed: float | None, deg: float | None) -> str:
    if is_missing(speed):
        return MISSING
    direction = compass(deg)
    return f"{speed:.0f} km/h" + ("" if direction == MISSING else f" {direction}")


def fmt_duration(td: timedelta | None) -> str:
    if td is None:
        return MISSING
    seconds = int(abs(td.total_seconds()))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    if seconds < 86400:
        h, m = divmod(seconds // 60, 60)
        return f"{h}h {m}m" if m else f"{h}h"
    d, h = divmod(seconds // 3600, 24)
    return f"{d}d {h}h" if h else f"{d}d"


def fmt_ago(at: datetime | None, now: datetime) -> str:
    if at is None:
        return MISSING
    delta = now - at
    if delta.total_seconds() < 0:
        return f"in {fmt_duration(-delta)}"
    return f"{fmt_duration(delta)} ago"


def fmt_ms(ms: float | None) -> str:
    if is_missing(ms):
        return MISSING
    if 0 < ms < 1:
        return "<1 ms"
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"


def fmt_pct(value: float | None, decimals: int = 0) -> str:
    return MISSING if is_missing(value) else f"{value:.{decimals}f}%"


def sanitize_text(text: str | None, max_len: int = 500) -> str:
    """Redact credential-like tokens and URLs from external text before display."""
    if not text:
        return ""
    clean = str(text).replace("\x00", "")
    clean = _AUTH_HEADER.sub(lambda m: f"{m.group(1)}=[redacted]", clean)
    clean = _SECRET_PATTERNS[0].sub(lambda m: f"{m.group(2)}=[redacted]", clean)
    clean = _SECRET_PATTERNS[1].sub("[url redacted]", clean)
    clean = _SECRET_PATTERNS[2].sub("[redacted]", clean)
    clean = _TOKEN_PREFIX.sub("[redacted]", clean)
    clean = _BEARER.sub(lambda m: f"{m.group(1)}=[redacted]", clean)
    return clean[:max_len] + ("…" if len(clean) > max_len else "")


_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>$:~#|!&@])")
_HEX_ID = re.compile(r"[0-9a-f]{32,64}")


def md(text: object, max_len: int = 500) -> str:
    """Sanitize, then escape Markdown: use for external text in captions, labels and notices."""
    return md_escape(sanitize_text("" if text is None else str(text), max_len))


def md_escape(text: str) -> str:
    """Escape Markdown only. Use alone for validated identifiers that redaction would hide.

    Streamlit also interprets ``:color[...]``, ``:material/...:`` and ``$...$``, so those
    characters are escaped with the CommonMark ones. Line breaks become spaces.
    """
    clean = " ".join(text.split())
    return _MD_SPECIAL.sub(r"\\\1", clean).replace("www.", "www\\.")


def fmt_run_id(run_id: str | None) -> str:
    """Run identifier for display. Long hexadecimal IDs look like credentials to the
    redaction rules, so they are shortened to a prefix that still matches the logs."""
    if not run_id:
        return MISSING
    if _HEX_ID.fullmatch(run_id):
        return f"{run_id[:8]}…"
    return sanitize_text(run_id, 80)


_BLANK_LINES = re.compile(r"[^\S\n]*(?:\r?\n[^\S\n]*){2,}")


def esc(text: object) -> str:
    """HTML-escape any value interpolated into trusted component markup."""
    # A blank line would end the HTML block and let Markdown render the rest.
    flat = _BLANK_LINES.sub("\n", "" if text is None else str(text))
    return html.escape(flat, quote=True)


def safe(text: str | None, max_len: int = 500) -> str:
    """Sanitize then escape: use for every externally sourced string in HTML."""
    return esc(sanitize_text(text, max_len))
