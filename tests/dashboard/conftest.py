"""Shared fixtures for dashboard tests (offline; no network, no credentials)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

APP_FILE = str(ROOT / "dashboard" / "app.py")
MODE_ENV = "AGENTWEATHER_DASHBOARD_MODE"

from dashboard.components.navigation import PAGES  # noqa: E402

PAGE_MODULES = [s.module for s in PAGES]
PAGE_TITLES = {s.module: s.title for s in PAGES}

LONDON = "demo-london-gb"
LAHORE = "demo-lahore-pk"
DUBAI = "demo-dubai-ae"
SYDNEY = "demo-sydney-au"
TORONTO = "demo-toronto-ca"
BERLIN = "demo-berlin-de"  # unregistered search candidate
UNKNOWN = "city-that-does-not-exist"

_TAG = re.compile(r"<[^>]+>")


def page_text(at, *, strip_tags: bool = True) -> str:
    """All user-visible text-ish elements of the rendered page, joined."""
    parts: list[str] = []
    for coll in (
        at.markdown,
        at.caption,
        at.warning,
        at.info,
        at.error,
        at.success,
        at.text,
        at.title,
        at.header,
        at.subheader,
    ):
        parts.extend(str(e.value) for e in coll)
    text = "\n".join(parts)
    return _TAG.sub(" ", text) if strip_tags else text


def raw_markup(at) -> str:
    return page_text(at, strip_tags=False)


@pytest.fixture(autouse=True)
def _clean_streamlit_caches(monkeypatch):
    """Isolate service/search caches and the data mode for every test."""
    import streamlit as st

    monkeypatch.delenv(MODE_ENV, raising=False)
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()


@pytest.fixture
def make_app(monkeypatch):
    """Factory: start the dashboard in ``mode`` with ``city_id`` selected, return AppTest."""
    from streamlit.testing.v1 import AppTest

    def _make(mode: str = "demo", city_id: str | None = LONDON, *, run: bool = True):
        monkeypatch.setenv(MODE_ENV, mode)
        import streamlit as st

        st.cache_resource.clear()
        at = AppTest.from_file(APP_FILE, default_timeout=120)
        if city_id is not None:
            at.session_state["aw_city_id"] = city_id
        if run:
            at.run()
        return at

    return _make


def goto(at, module: str):
    at.switch_page(f"views/{module}.py")
    at.run()
    return at
