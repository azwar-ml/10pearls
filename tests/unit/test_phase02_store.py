"""Mocked SDK provisioning, group validation and write options."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from agentweather.storage.feature_store import HopsworksStore, StorageError, provision_plan
from agentweather.storage.phase02_schema import CITIES, FEATURES, TABLES, TARGETS, VIEWS


class FakeStore:
    def __init__(self):
        self.groups = {}
        self.views = {}
        self.created = []

    def get_feature_groups(self):
        return list(self.groups.values())

    def get_feature_group(self, name, version):
        return self.groups.get((name, version))

    def get_feature_view(self, name, version):
        return self.views.get((name, version))

    def create_feature_group(self, name, **kwargs):
        self.created.append(("group", name))
        group = SimpleNamespace(
            id=len(self.created),
            schema=kwargs["features"],
            event_time=kwargs["event_time"],
            primary_key=kwargs["primary_key"],
            time_travel_format=kwargs["time_travel_format"],
            online_enabled=kwargs["online_enabled"],
        )
        group.save = lambda: self.groups.update({(name, kwargs["version"]): group})
        group.select = lambda columns: SimpleNamespace(
            _left_feature_group=group,
            columns=columns,
        )
        return group

    def create_feature_view(self, name, **kwargs):
        self.created.append(("view", name))
        self.views[name, kwargs["version"]] = SimpleNamespace(
            query=kwargs["query"],
            labels=kwargs["labels"],
            schema=[SimpleNamespace(name=name) for name in kwargs["query"].columns],
        )


def test_plan_and_provision_guard(monkeypatch):
    sdk = FakeStore()
    module = ModuleType("hsfs.feature")
    module.Feature = lambda name, kind, primary: SimpleNamespace(name=name, type=kind)
    monkeypatch.setitem(sys.modules, "hsfs.feature", module)
    adapter = HopsworksStore(sdk, "project", "5.2.5", "test-host")
    plan = provision_plan()
    assert len(plan["groups"]) == 6 and len(plan["views"]) == 3
    assert all(not group["online"] for group in plan["groups"])
    assert len({table.name for table in TABLES}) == 6
    assert {spec.table.name for spec in VIEWS} >= {FEATURES.name, TARGETS.name}
    preview = adapter.inspect()
    assert all(value == "missing" for value in preview["groups"].values())
    with pytest.raises(StorageError, match="approval"):
        adapter.provision("unapproved")
    assert not sdk.created
    applied = adapter.provision(preview["plan_id"])
    assert all(value == "compatible" for value in applied["groups"].values())
    assert all(value == "compatible" for value in applied["views"].values())
    assert len(sdk.created) == 9
    adapter.provision(applied["plan_id"])
    adapter.provision(preview["plan_id"])
    assert len(sdk.created) == 9
    sdk.groups[CITIES.name, CITIES.version].event_time = "wrong"
    conflict = adapter.inspect()
    with pytest.raises(StorageError, match="conflict"):
        adapter.provision(conflict["plan_id"])
    assert len(sdk.created) == 9


def test_hudi_batch_upsert_uses_offline_store_without_overwrite(monkeypatch):
    sdk = FakeStore()
    adapter = HopsworksStore(sdk, "project", "5.2.5")
    captured = {}

    class Frame:
        def __init__(self, rows, dtype):
            assert dtype is object
            captured["rows"] = rows

    pandas = ModuleType("pandas")
    pandas.DataFrame = Frame
    monkeypatch.setitem(sys.modules, "pandas", pandas)

    def insert(frame, **options):
        captured["options"] = options

    monkeypatch.setattr(adapter, "group", lambda table: SimpleNamespace(insert=insert))
    row = {
        "city_id": "city",
        "origin": 123,
        "feature": "temperature_c",
        "value": 12,
        "provider": "openweather",
        "method": "observed",
        "schema_version": 1,
    }
    assert adapter.upsert(FEATURES, [row, row]) == 1
    assert captured["rows"] == [row]
    assert captured["options"] == {
        "overwrite": False,
        "operation": "upsert",
        "storage": "offline",
        "wait": True,
    }
    with pytest.raises(StorageError, match="schema"):
        adapter.upsert(FEATURES, [{}])
