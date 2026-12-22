"""City-local time rendering with IANA zones. All inputs are UTC-aware datetimes."""

from __future__ import annotations

from datetime import UTC, datetime
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dashboard.utils.formatting import MISSING


@lru_cache(maxsize=64)
def zone(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        return ZoneInfo("UTC")


def to_local(at: datetime, tz_name: str) -> datetime:
    if at.tzinfo is None:
        raise ValueError("naive datetimes are not accepted; pass a UTC-aware instant")
    return at.astimezone(zone(tz_name))


def utc_offset_label(at: datetime, tz_name: str) -> str:
    """e.g. 'UTC+05:00'. Preserves DST offsets and fold disambiguation."""
    offset = to_local(at, tz_name).utcoffset()
    if offset is None:
        return "UTC"
    total = int(offset.total_seconds() // 60)
    sign = "+" if total >= 0 else "-"
    h, m = divmod(abs(total), 60)
    return f"UTC{sign}{h:02d}:{m:02d}"


def fmt_local(at: datetime | None, tz_name: str, pattern: str = "%d %b %Y, %H:%M") -> str:
    if at is None:
        return MISSING
    local = to_local(at, tz_name)
    abbr = local.tzname() or ""
    return f"{local.strftime(pattern)} {abbr}".strip()


def fmt_local_time(at: datetime | None, tz_name: str) -> str:
    return fmt_local(at, tz_name, "%H:%M")


def fmt_local_hour(at: datetime | None, tz_name: str) -> str:
    if at is None:
        return MISSING
    return to_local(at, tz_name).strftime("%H:%M")


def fmt_utc(at: datetime | None) -> str:
    if at is None:
        return MISSING
    return at.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def local_series(points: list[datetime], tz_name: str) -> list[datetime]:
    """Convert UTC instants to naive local wall-clock times for Plotly axes.

    Plotly.js discards offsets, so axes receive wall-clock values and hover text
    should include the offset via ``utc_offset_label``. Use ``local_hover`` for that.
    """
    return [to_local(p, tz_name).replace(tzinfo=None) for p in points]


def local_hover(points: list[datetime], tz_name: str) -> list[str]:
    """Unambiguous hover labels, e.g. '14 Mar 06:00 PKT (UTC+05:00)', safe across DST folds."""
    out = []
    for p in points:
        local = to_local(p, tz_name)
        out.append(
            f"{local.strftime('%d %b %H:%M')} {local.tzname() or ''} "
            f"({utc_offset_label(p, tz_name)})"
        )
    return out
