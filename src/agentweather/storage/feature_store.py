"""Offline-first Hopsworks 5.2.5 adapter and an in-memory test implementation."""

import json
import logging
from collections.abc import Iterable
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from hashlib import sha256
from numbers import Integral, Real
from time import sleep
from typing import Protocol

from agentweather.core.exceptions import AgentWeatherError
from agentweather.core.http import _retry_after
from agentweather.core.settings import Settings
from agentweather.schemas.cities import is_synthetic_city
from agentweather.storage.phase02_schema import (
    CITIES,
    CITIES_V2,
    DEMAND_TABLES,
    TABLES,
    VIEWS,
    Table,
    View,
)


class StorageError(AgentWeatherError):
    """Safe stage-level database error."""


class Store(Protocol):
    def read(
        self, table: Table, city_id: str, *, start: int | None = None, end: int | None = None
    ) -> list[dict]: ...
    def upsert(self, table: Table, rows: Iterable[dict]) -> int: ...
    def active_cities(self, table: Table = CITIES) -> list[dict]: ...
    def registry_rows(self, table: Table) -> list[dict]: ...


def _registry_table(table: Table) -> None:
    if table not in (CITIES, CITIES_V2):
        raise StorageError("expected_registry_table")


def _rows(table: Table, rows: Iterable[dict]) -> list[dict]:
    nullable = {
        "english_name",
        "region",
        "issued_at",
        "interval_hours",
        "direction_sin",
        "direction_cos",
    }
    types = {"string": str, "bigint": Integral, "double": Real, "boolean": bool}
    unique = {}
    for row in rows:
        if row.keys() != table.columns.keys() or any(row[key] is None for key in table.keys):
            raise StorageError("invalid_row_schema")
        for key, kind in table.columns.items():
            value = row[key]
            if value is None and key in nullable:
                continue
            if not isinstance(value, types[kind]) or (
                isinstance(value, bool) and kind != "boolean"
            ):
                raise StorageError("invalid_row_type")
        unique[tuple(row[key] for key in table.keys)] = row.copy()
    return list(unique.values())


class MemoryStore:
    def __init__(self):
        self.tables: dict[tuple[str, int], dict[tuple, dict]] = {}

    def read(self, table, city_id, *, start=None, end=None):
        return [
            row.copy()
            for row in self.tables.get((table.name, table.version), {}).values()
            if row["city_id"] == city_id
            and (start is None or row[table.time] >= start)
            and (end is None or row[table.time] <= end)
        ]

    def upsert(self, table, rows):
        unique = _rows(table, rows)
        self.tables.setdefault((table.name, table.version), {}).update(
            (tuple(row[key] for key in table.keys), row) for row in unique
        )
        return len(unique)

    def active_cities(self, table=CITIES):
        return [
            row.copy()
            for row in self.tables.get((table.name, table.version), {}).values()
            if row["active"]
        ]

    def registry_rows(self, table):
        _registry_table(table)
        return [row.copy() for row in self.tables.get((table.name, table.version), {}).values()]


@contextmanager
def _quiet_sdk():
    # Vendor output may contain account details. Discard rather than retaining buffers.
    from os import devnull

    level = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with open(devnull, "w", encoding="utf-8") as sink:
            with redirect_stdout(sink), redirect_stderr(sink):
                yield
    finally:
        logging.disable(level)


def _sdk_call(stage, operation, *, retry=False):
    for attempt in range(2 if retry else 1):
        try:
            with _quiet_sdk():
                return operation()
        except Exception as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            retry_after = _retry_after(getattr(response, "headers", {}).get("Retry-After"))
            if attempt == 0 and retry and status in (429, 502, 503, 504) and retry_after <= 10:
                sleep(max(1, retry_after))
                continue
            suffix = f"_http_{status}" if isinstance(status, int) else ""
            raise StorageError(f"{stage}{suffix}") from None
    raise AssertionError("unreachable")


@contextmanager
def connect_store(settings: Settings, *, metadata_only: bool = False):
    settings.require_credentials("hopsworks")
    import hopsworks
    from hopsworks_common.client import _get_connection

    if hopsworks.__version__ != "5.2.5":
        raise StorageError("unsupported_sdk_version")
    try:
        project = _sdk_call(
            "login",
            lambda: hopsworks.login(
                host=settings.hopsworks_host,
                port=443,
                hostname_verification=True,
                project=settings.hopsworks_project,
                api_key_value=settings.hopsworks_api_key.get_secret_value(),
                engine="training" if metadata_only else "python",
            ),
        )
        if project.name != settings.hopsworks_project:
            raise StorageError("project_mismatch")
        backend = _sdk_call("backend_version", lambda: _get_connection().backend_version)
        if not isinstance(backend, str) or backend.split(".")[:2] != ["5", "2"]:
            raise StorageError("backend_version_mismatch")
        fs = _sdk_call("feature_store", project.get_feature_store, retry=True)
        yield HopsworksStore(fs, settings.hopsworks_project, backend, settings.hopsworks_host)
    finally:
        try:
            _sdk_call("logout", hopsworks.logout)
        except StorageError:
            pass


def provision_plan(*, demand: bool = False) -> dict:
    return {
        "groups": [
            {
                "name": table.name,
                "version": table.version,
                "primary_key": table.keys,
                "event_time": table.time,
                "columns": table.columns,
                "time_travel_format": "HUDI",
                "online": False,
            }
            for table in (DEMAND_TABLES if demand else TABLES)
        ],
        "views": [
            {
                "name": view.name,
                "version": view.version,
                "group": view.table.name,
                "group_version": view.table.version,
                "columns": view.columns,
                "labels": view.labels,
            }
            for view in (() if demand else VIEWS)
        ],
    }


class HopsworksStore:
    def __init__(self, feature_store, project: str, backend: str, host: str = ""):
        self.fs = feature_store
        self.project = project
        self.backend = backend
        self.host = host
        self._materialized = set()

    def _has_commits(self, group):
        if group.id not in self._materialized and _sdk_call(
            "offline_timeline",
            lambda: group.commit_details(limit=1),
            retry=True,
        ):
            self._materialized.add(group.id)
        return group.id in self._materialized

    def _get_group(self, table):
        return _sdk_call(
            "group_metadata",
            lambda: self.fs.get_feature_group(
                table.name,
                version=table.version,
            ),
            retry=True,
        )

    @staticmethod
    def _compatible(table, group):
        return (
            set(group.primary_key) == set(table.keys)
            and group.event_time == table.time
            and {feature.name: feature.type.lower() for feature in group.schema} == table.columns
            and group.time_travel_format == "HUDI"
            and not group.online_enabled
        )

    def group(self, table):
        group = self._get_group(table)
        if group is None:
            raise StorageError("missing_group")
        if not self._compatible(table, group):
            raise StorageError("group_schema_conflict")
        return group

    def _get_view(self, view):
        return _sdk_call(
            "view_metadata",
            lambda: self.fs.get_feature_view(
                view.name,
                version=view.version,
            ),
            retry=True,
        )

    def _compatible_view(self, spec, view):
        group = self._get_group(spec.table)
        return (
            group is not None
            and view.query._left_feature_group.id == group.id
            and {field.name for field in view.schema} == set(spec.columns)
            and set(view.labels or ()) == set(spec.labels)
        )

    def read(self, table, city_id, *, start=None, end=None):
        group = self.group(table)
        if not self._has_commits(group):
            return []

        def query_rows():
            query = group.filter(group["city_id"] == city_id)
            if start is not None:
                query = query.filter(group[table.time] >= start)
            if end is not None:
                query = query.filter(group[table.time] <= end)
            frame = query.read(online=False)
            return frame.astype(object).where(frame.notna(), None).to_dict("records")

        rows = _sdk_call("read", query_rows, retry=True)
        if any(row["city_id"] != city_id for row in rows):
            raise StorageError("city_scope_violation")
        return rows

    def active_cities(self, table=CITIES):
        group = self.group(table)
        if not self._has_commits(group):
            return []
        return _sdk_call(
            "read_registry",
            lambda: (
                group.filter(group["active"] == True).read(online=False).to_dict("records")  # noqa: E712
            ),
            retry=True,
        )

    def registry_rows(self, table):
        _registry_table(table)
        group = self.group(table)
        if not self._has_commits(group):
            return []

        def read_rows():
            frame = group.read(online=False)
            return frame.astype(object).where(frame.notna(), None).to_dict("records")

        return _sdk_call("read_registry", read_rows, retry=True)

    def upsert(self, table, rows):
        batch = _rows(table, rows)
        if not batch:
            return 0
        group = self.group(table)
        import pandas as pd

        # The SDK serializes Pandas tuples directly with Avro. Preserve Python None
        # and bool rather than producing Pandas NA or NumPy bool_ extension values.
        frame = pd.DataFrame(batch, dtype=object)
        # SDK timeout/ambiguous writes are replayed with the same identities by the operator.
        _sdk_call(
            "upsert",
            lambda: group.insert(
                frame,
                overwrite=False,
                operation="upsert",
                storage="offline",
                wait=True,
            ),
        )
        return len(batch)

    def read_view(self, spec: View, city_id: str, *, start: int, end: int):
        import pandas as pd

        if is_synthetic_city(city_id):
            return pd.DataFrame(columns=spec.columns)
        view = self._get_view(spec)
        if view is None or not self._compatible_view(spec, view):
            raise StorageError("missing_or_incompatible_view")
        # Use the validated projected query so filtering is enforced before fetching.
        group = self.group(spec.table)
        if not self._has_commits(group):
            return pd.DataFrame(columns=spec.columns)
        query = view.query.filter(group["city_id"] == city_id)
        query = query.filter(group[spec.table.time] >= start).filter(group[spec.table.time] <= end)
        rows = _sdk_call("offline_view", lambda: query.read(online=False), retry=True)
        if not rows["city_id"].eq(city_id).all():
            raise StorageError("city_scope_violation")
        return rows

    def inspect(self, *, demand: bool = False) -> dict:
        try:
            existing_groups = len(
                _sdk_call(
                    "group_inventory",
                    self.fs.get_feature_groups,
                    retry=True,
                )
            )
        except StorageError:
            existing_groups = None
        groups = {}
        views = {}
        for table in DEMAND_TABLES if demand else TABLES:
            group = self._get_group(table)
            groups[table.name] = (
                "missing"
                if group is None
                else "compatible"
                if self._compatible(table, group)
                else "conflict"
            )
        for spec in () if demand else VIEWS:
            view = self._get_view(spec)
            views[spec.name] = (
                "missing"
                if view is None
                else "compatible"
                if self._compatible_view(spec, view)
                else "conflict"
            )
        status = {"groups": groups, "views": views}
        return {
            "project": self.project,
            "backend": self.backend,
            "existing_group_versions_visible": existing_groups,
            "capacity": "storage and resource quota not exposed by the SDK metadata check",
            **status,
            "plan_id": self._plan_id(status, demand=demand),
        }

    def _plan_id(self, status: dict, *, demand: bool) -> str:
        fingerprint = json.dumps(
            [self.host, self.project, self.backend, provision_plan(demand=demand), status],
            sort_keys=True,
        )
        return sha256(fingerprint.encode()).hexdigest()[:16]

    def provision(self, approval: str, *, demand: bool = False) -> dict:
        plan = self.inspect(demand=demand)
        if "conflict" in (*plan["groups"].values(), *plan["views"].values()):
            raise StorageError("existing_schema_conflict")
        # An approval for this exact, initially absent schema remains valid when
        # a previous run has already created some verified compatible resources.
        initial = {kind: dict.fromkeys(plan[kind], "missing") for kind in ("groups", "views")}
        if approval not in {plan["plan_id"], self._plan_id(initial, demand=demand)}:
            raise StorageError("approval_does_not_match_current_plan")
        from hsfs.feature import Feature

        for table in DEMAND_TABLES if demand else TABLES:
            if plan["groups"][table.name] == "missing":

                def create(table=table):
                    # Recheck immediately before creation. A compatible resource is reused.
                    if self._get_group(table) is not None:
                        self.group(table)
                        return
                    group = self.fs.create_feature_group(
                        table.name,
                        version=table.version,
                        primary_key=list(table.keys),
                        event_time=table.time,
                        online_enabled=False,
                        time_travel_format="HUDI",
                        statistics_config=False,
                        features=[
                            Feature(name, typ, primary=name in table.keys)
                            for name, typ in table.columns.items()
                        ],
                    )
                    group.save()

                _sdk_call("create_group", create)
        for spec in () if demand else VIEWS:
            if plan["views"][spec.name] == "missing":

                def create_view(spec=spec):
                    existing = self._get_view(spec)
                    if existing is not None:
                        if not self._compatible_view(spec, existing):
                            raise StorageError("view_schema_conflict")
                        return
                    self.fs.create_feature_view(
                        spec.name,
                        version=spec.version,
                        query=self.group(spec.table).select(list(spec.columns)),
                        labels=list(spec.labels),
                        logging_enabled=False,
                    )

                _sdk_call("create_view", create_view)
        return self.inspect(demand=demand)
