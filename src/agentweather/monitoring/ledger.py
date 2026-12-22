"""Opt-in local execution ledger. It contains no provider records or prompts."""

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from agentweather.monitoring.telemetry import Domain, RunKind, RunMetric
from agentweather.schemas.cities import is_synthetic_city
from agentweather.schemas.time import as_utc

SCHEMA = """
CREATE TABLE IF NOT EXISTS execution_v1 (
    city_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    execution_id TEXT NOT NULL,
    domain TEXT NOT NULL,
    at_utc TEXT NOT NULL,
    metrics TEXT NOT NULL,
    PRIMARY KEY (city_id, kind, execution_id)
);
CREATE INDEX IF NOT EXISTS execution_window_v1 ON execution_v1(city_id, kind, domain, at_utc);
"""


def _iso(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("expected UTC-aware ledger timestamp")
    return as_utc(value).isoformat(timespec="microseconds")


class LedgerError(RuntimeError):
    """Sanitized local storage failure."""


class LocalLedger:
    def __init__(self, path: Path):
        self.path = path.resolve()

    def append(self, event: RunMetric) -> None:
        try:
            self._append(event)
        except (OSError, sqlite3.Error):
            raise LedgerError("local telemetry write unavailable") from None

    def _append(self, event: RunMetric) -> None:
        checked = RunMetric.model_validate(event.model_dump())
        identity = (checked.city_id, checked.kind, checked.execution_id)
        payload = checked.model_dump_json()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=3)) as connection, connection:
            connection.executescript(SCHEMA)
            connection.execute(
                "INSERT INTO execution_v1 VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                (*identity, checked.domain, _iso(checked.at), payload),
            )
            row = connection.execute(
                "SELECT metrics FROM execution_v1 WHERE city_id=? AND kind=? AND execution_id=?",
                identity,
            ).fetchone()
            if row is None or RunMetric.model_validate_json(row[0]) != checked:
                raise ValueError("ledger identity conflicts with existing metadata")

    def read(
        self,
        *,
        city_id: str,
        kind: RunKind,
        domain: Domain,
        start: datetime,
        end: datetime,
        limit: int = 500,
    ) -> tuple[list[RunMetric], bool]:
        first, last = _iso(start), _iso(end)
        if is_synthetic_city(city_id) or first >= last or not 1 <= limit <= 1000:
            raise ValueError("invalid ledger scope")
        if not self.path.exists():
            return [], False
        try:
            with closing(
                sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True, timeout=3)
            ) as conn:
                rows = conn.execute(
                    "SELECT metrics FROM execution_v1 "
                    "WHERE city_id=? AND kind=? AND domain=? AND at_utc>=? AND at_utc<? "
                    "ORDER BY at_utc DESC, execution_id DESC LIMIT ?",
                    (city_id, kind, domain, first, last, limit + 1),
                ).fetchall()
        except sqlite3.Error:
            raise LedgerError("local telemetry read unavailable") from None
        items = [RunMetric.model_validate_json(payload) for (payload,) in rows[:limit]]
        if any(
            (item.city_id, item.kind, item.domain) != (city_id, kind, domain)
            or not first <= _iso(item.at) < last
            for item in items
        ):
            raise ValueError("invalid ledger row scope")
        return items, len(rows) > limit
