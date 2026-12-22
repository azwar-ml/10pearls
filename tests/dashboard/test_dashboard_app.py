"""End-to-end Streamlit AppTest coverage: startup, navigation, every page, modes, security."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
from conftest import (
    BERLIN,
    DUBAI,
    LAHORE,
    LONDON,
    PAGE_MODULES,
    PAGE_TITLES,
    SYDNEY,
    TORONTO,
    UNKNOWN,
    goto,
    page_text,
    raw_markup,
)

from dashboard.components.attribution import PORTFOLIO_URL
from dashboard.services.demo_service import DemoDashboardDataService

DASH = Path(__file__).resolve().parents[2] / "dashboard"
CITY_MATRIX = [LAHORE, DUBAI, SYDNEY, TORONTO, BERLIN, UNKNOWN]


def _exceptions(at) -> list[str]:
    return [str(e.value) for e in at.exception]


# ------------------------------------------------------------------ startup / navigation


def test_startup_demo_banner_and_sidebar(make_app):
    at = make_app("demo", LONDON)
    assert not _exceptions(at)
    text = page_text(at)
    assert "DEMONSTRATION MODE" in text
    assert "Not real or current" in text
    assert "Data mode:" in text and "Demonstration data" in text
    # city selector + navigation
    assert at.sidebar.selectbox(key="aw_sidebar_city").value == LONDON
    assert at.session_state["aw_city_id"] == LONDON
    assert "Weather Overview" in text


def test_page_registry_has_ten_pages_with_files():
    assert len(PAGE_MODULES) == 10
    for m in PAGE_MODULES:
        assert (DASH / "views" / f"{m}.py").is_file()


@pytest.mark.parametrize("module", PAGE_MODULES)
def test_every_page_renders_for_london(make_app, module):
    at = make_app("demo", LONDON)
    goto(at, module)
    assert not _exceptions(at), _exceptions(at)
    text = page_text(at)
    assert PAGE_TITLES[module] in text
    assert "DEMONSTRATION MODE" in text
    assert "London" in text


@pytest.mark.parametrize("city_id", CITY_MATRIX)
def test_every_page_renders_for_city_matrix(make_app, city_id):
    at = make_app("demo", city_id)
    failures: dict[str, list[str]] = {}
    if _exceptions(at):
        failures["app"] = _exceptions(at)
    for module in PAGE_MODULES:
        goto(at, module)
        if _exceptions(at):
            failures[module] = _exceptions(at)
        assert "DEMONSTRATION MODE" in page_text(at), module
    assert not failures, failures


def test_overview_has_charts_for_london(make_app):
    at = make_app("demo", LONDON)
    assert not _exceptions(at)
    assert len(at.get("plotly_chart")) >= 1


def test_unknown_city_id_does_not_crash_and_falls_back(make_app):
    at = make_app("demo", UNKNOWN)
    assert not _exceptions(at)
    # Unknown id is replaced by first registered city rather than crashing.
    assert at.session_state["aw_city_id"] != UNKNOWN


def test_unregistered_city_shows_not_onboarded_state(make_app):
    at = make_app("demo", BERLIN)
    assert not _exceptions(at)
    assert at.session_state["aw_city_id"] == BERLIN
    text = page_text(at).lower()
    assert "not" in text and ("onboard" in text or "unavailable" in text or "pending" in text)
    goto(at, "overview")
    assert not _exceptions(at)
    assert len(at.get("plotly_chart")) == 0 or "unavailable" in page_text(at).lower()


# ------------------------------------------------------------------ live (unavailable) mode


@pytest.mark.parametrize("module", PAGE_MODULES)
def test_live_mode_pages_render_without_synthetic_data(make_app, module):
    at = make_app("unavailable", None)
    assert not _exceptions(at)
    goto(at, module)
    assert not _exceptions(at), _exceptions(at)
    text = page_text(at)
    assert "BACKEND NOT CONNECTED" in text
    assert "DEMONSTRATION MODE" not in text
    assert "Demonstration data" not in text.replace("Data mode", "")
    for demo_city in ("London", "Lahore", "Tokyo", "Dubai", "Sydney", "Toronto", "New York"):
        assert demo_city not in text, (module, demo_city)
    assert len(at.dataframe) == 0, module
    assert len(at.get("plotly_chart")) == 0, module


def test_live_mode_with_demo_city_id_in_session_still_empty(make_app):
    at = make_app("unavailable", LONDON)
    assert not _exceptions(at)
    text = page_text(at)
    assert "BACKEND NOT CONNECTED" in text
    assert "London" not in text
    assert len(at.get("plotly_chart")) == 0
    assert at.session_state["aw_city_id"] != LONDON or "London" not in text


def test_live_mode_data_label_not_demo(make_app):
    at = make_app("unavailable", None)
    assert "Live · backend not connected" in page_text(at)


# ------------------------------------------------------------------ city selection / search


def test_city_switch_via_sidebar_persists_across_pages(make_app):
    at = make_app("demo", LONDON)
    at.sidebar.selectbox(key="aw_sidebar_city").select(LAHORE).run()
    assert at.session_state["aw_city_id"] == LAHORE
    assert not _exceptions(at)
    assert "Lahore" in page_text(at)
    goto(at, "air_quality")
    assert at.session_state["aw_city_id"] == LAHORE
    assert "Lahore" in page_text(at)
    goto(at, "system_health")
    assert at.session_state["aw_city_id"] == LAHORE
    assert at.sidebar.selectbox(key="aw_sidebar_city").value == LAHORE


def test_recent_cities_tracked(make_app):
    at = make_app("demo", LONDON)
    at.sidebar.selectbox(key="aw_sidebar_city").select(TORONTO).run()
    at.sidebar.selectbox(key="aw_sidebar_city").select(LAHORE).run()
    assert at.session_state["aw_recent_cities"][:2] == [LAHORE, TORONTO]


def test_recent_city_button_switches_city(make_app):
    """Regression (senior review C1): non-sidebar switches must not revert."""
    at = make_app("demo", LONDON)
    at.sidebar.selectbox(key="aw_sidebar_city").select(LAHORE).run()
    at.sidebar.button(key=f"aw_recent_{LONDON}").click().run()
    assert at.session_state["aw_city_id"] == LONDON
    at.run()  # a further rerun must not restore the previous selection
    assert at.session_state["aw_city_id"] == LONDON
    assert at.sidebar.selectbox(key="aw_sidebar_city").value == LONDON


def test_global_locations_open_switches_city(make_app):
    at = make_app("demo", LONDON)
    goto(at, "global_locations")
    at.selectbox(key="locations_open_pick").select("demo-tokyo-jp").run()
    at.button(key="locations_open_btn").click().run()
    at.run()
    assert at.session_state["aw_city_id"] == "demo-tokyo-jp"
    goto(at, "overview")
    assert at.session_state["aw_city_id"] == "demo-tokyo-jp"
    assert "Tokyo" in page_text(at)


def test_search_open_city_switches_to_unregistered_candidate(make_app):
    at = make_app("demo", LONDON)
    _submit_search(at, "Berlin")
    at.button(key="aw_header_search_open").click().run()
    at.run()
    assert at.session_state["aw_city_id"] == BERLIN
    assert at.sidebar.selectbox(key="aw_sidebar_city").value == BERLIN
    # Search is read-only: the candidate is not registered.
    assert BERLIN not in [c.city_id for c in DemoDashboardDataService().list_cities()]


def _submit_search(at, query: str, country: str = ""):
    at.text_input(key="aw_header_search_q").set_value(query)
    at.text_input(key="aw_header_search_c").set_value(country)
    next(b for b in at.button if b.proto.form_id).click()
    at.run()


def test_search_london_ca_returns_only_canadian_candidate(make_app):
    before = [c.city_id for c in DemoDashboardDataService().list_cities()]
    at = make_app("demo", LONDON)
    _submit_search(at, "London", "CA")
    assert not _exceptions(at)
    res = at.session_state["aw_search_result"]
    assert [c.city_id for c in res.candidates] == ["demo-london-ca-on"]
    assert res.registered_ids == []
    assert [c.city_id for c in DemoDashboardDataService().list_cities()] == before
    assert at.session_state["aw_city_id"] == LONDON  # search alone never switches city


def test_search_london_without_country_lists_both(make_app):
    at = make_app("demo", LAHORE)
    _submit_search(at, "London")
    ids = [c.city_id for c in at.session_state["aw_search_result"].candidates]
    assert set(ids) == {"demo-london-gb", "demo-london-ca-on"}


def test_search_blank_query_warns(make_app):
    at = make_app("demo", LONDON)
    _submit_search(at, "   ")
    assert any("Enter a city name" in w.value for w in at.warning)
    assert (
        "aw_search_result" not in at.session_state
        or not at.session_state["aw_search_result"].candidates
    )


def test_search_unknown_query_shows_no_results(make_app):
    at = make_app("demo", LONDON)
    _submit_search(at, "Zzyzxville")
    assert not _exceptions(at)
    res = at.session_state["aw_search_result"]
    assert res.candidates == []
    assert "No matching cities" in page_text(at) or "No cities found" in page_text(at)


def test_search_hostile_input_is_escaped(make_app):
    at = make_app("demo", LONDON)
    _submit_search(at, "<script>alert(1)</script>")
    assert not _exceptions(at)
    assert "<script>alert(1)</script>" not in raw_markup(at)


# ------------------------------------------------------------------ cache-state / model states


def test_global_locations_shows_all_cache_state_labels(make_app):
    from dashboard.components.status_panel import CACHE_STATE_META

    at = make_app("demo", LONDON)
    goto(at, "global_locations")
    assert not _exceptions(at)
    text = page_text(at)
    labels = [v[0] for v in CACHE_STATE_META.values()]
    assert len(labels) == 8
    missing = [lab for lab in labels if lab not in text]
    assert not missing, missing


def test_dubai_header_shows_model_not_initialized(make_app):
    at = make_app("demo", DUBAI)
    text = page_text(at)
    assert "Model not initialized" in text
    assert "Initializing" in text


def test_dubai_labels_provider_forecast_not_ml(make_app):
    at = make_app("demo", DUBAI)
    text = page_text(at)
    assert "Provider forecast" in text
    assert "AgentWeather ML" not in text


def test_sydney_header_shows_expired(make_app):
    at = make_app("demo", SYDNEY)
    text = page_text(at)
    assert "Expired" in text
    assert "Insufficient historical data" in text


@pytest.mark.parametrize("city_id", [DUBAI, SYDNEY])
def test_model_performance_not_initialized_state(make_app, city_id):
    at = make_app("demo", city_id)
    goto(at, "model_performance")
    assert not _exceptions(at)
    text = page_text(at).lower()
    assert "not initialized" in text
    assert "pending training" in text or "insufficient" in text
    assert len(at.get("plotly_chart")) == 0


@pytest.mark.parametrize("module", ["explainability", "drift_monitoring"])
def test_model_dependent_pages_dubai_not_initialized(make_app, module):
    at = make_app("demo", DUBAI)
    goto(at, module)
    assert not _exceptions(at)
    assert "not initialized" in page_text(at).lower()


def test_explainability_wind_direction_unsupported(make_app):
    from dashboard.services.contracts import Output

    at = make_app("demo", LONDON)
    goto(at, "explainability")
    assert not _exceptions(at)
    at.selectbox(key="xai_output").select(Output.WIND_DIRECTION).run()
    assert not _exceptions(at)
    text = page_text(at)
    assert "Explanations not supported for Wind direction" in text


def test_model_performance_london_has_charts(make_app):
    at = make_app("demo", LONDON)
    goto(at, "model_performance")
    assert not _exceptions(at)
    assert len(at.get("plotly_chart")) >= 1


# ------------------------------------------------------------------ security


FORBIDDEN_RENDERED = [
    "appid=",
    "Bearer ",
    "api_key",
    "API_KEY",
    "http://",
    "https://",
    "GROQ_API_KEY",
    "HOPSWORKS_API_KEY",
    "gsk_",
]


@pytest.mark.parametrize("module", PAGE_MODULES)
def test_no_credentials_or_urls_rendered(make_app, module):
    at = make_app("demo", LONDON)
    goto(at, module)
    assert not _exceptions(at)
    blob = raw_markup(at).replace(PORTFOLIO_URL, "")  # the one allowed author link
    for el in list(at.dataframe):
        blob += "\n" + el.value.to_csv() if hasattr(el.value, "to_csv") else ""
    for bad in FORBIDDEN_RENDERED:
        assert bad not in blob, (module, bad)


def test_no_credentials_in_system_health_across_cities(make_app):
    for city in (LAHORE, DUBAI):
        at = make_app("demo", city)
        goto(at, "system_health")
        blob = raw_markup(at)
        assert not re.search(r"(?i)(appid|api[_-]?key|token|secret|password)\s*[=:]\s*\S", blob)


def test_static_scan_no_network_clients_or_env_reads():
    banned_imports = {"httpx", "requests", "dotenv", "urllib3", "aiohttp", "socket", "hopsworks"}
    banned_imports |= {"groq", "openai", "langgraph"}
    problems = []
    for path in DASH.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module.split(".")[0]]
            else:
                continue
            for n in names:
                if n in banned_imports:
                    problems.append(f"{path.name}: imports {n}")
                if n == "urllib" and "request" in ast.dump(node):
                    problems.append(f"{path.name}: imports urllib.request")
        src = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(src.splitlines(), 1):
            if re.search(r"open\([^)]*\.env|read_text\([^)]*\.env|load_dotenv|\.env\b", line):
                problems.append(f"{path.name}:{lineno}: touches .env")
    assert not problems, problems


def test_static_scan_only_expected_env_var_read():
    hits = []
    for path in DASH.rglob("*.py"):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "os.environ" in line or "getenv(" in line:
                hits.append(f"{path.relative_to(DASH).as_posix()}:{lineno}")
    assert hits and all(h.startswith("services/data_service.py:") for h in hits), hits


def test_dashboard_never_calls_agentweather_backends_directly():
    """Views and components must go through DashboardDataService (no storage/clients)."""
    problems = []
    for sub in ("views", "components"):
        for path in (DASH / sub).glob("*.py"):
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                m = re.match(r"\s*(from|import)\s+agentweather\.(\w+)", line)
                if m and m.group(2) not in ("schemas",):
                    problems.append(f"{sub}/{path.name}:{lineno}: {line.strip()}")
    assert not problems, problems


def test_live_mode_without_backend_does_not_suggest_searching(make_app):
    at = make_app("unavailable")
    text = page_text(at)
    assert "not connected" in text
    assert "Use Search" not in text
