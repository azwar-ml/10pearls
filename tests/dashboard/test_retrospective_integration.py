"""Exercise scope validation and stock live rendering without private artifacts or providers."""

from copy import deepcopy

import pytest
from conftest import goto, page_text

from agentweather.dashboard_adapter import LiveDashboardDataService
from dashboard.services.data_service import create_service
from dashboard.services.review_evidence import validate_review

CITY = "ow-2232adbc036f53fd6a87dda3"
DOMAIN = "retrospective_era5_reference"


@pytest.fixture
def review():
    return {
        "schema_version": 1,
        "city_id": CITY,
        "domain": DOMAIN,
        "promotion": "blocked",
        "attribution": "Open-Meteo ERA5 / Copernicus Climate Change Service",
        "source_link": "https://open-meteo.com/en/licence",
        "monitoring": {
            "city_id": CITY,
            "generated_at": "2026-03-01T00:00:00Z",
            "executions": [],
            "reference": {
                "city_id": CITY,
                "dataset_version": "test-fixture",
                "run_id": "test-run",
                "feature_signature": "fixture",
                "policy_sha256": "a" * 64,
                "report_sha256": "b" * 64,
                "dataset_manifest_sha256": "c" * 64,
                "version": "test-version",
                "windows": {
                    "start": "2025-11-01T00:00:00Z",
                    "recent_start": "2025-11-08T00:00:00Z",
                    "end": "2025-11-15T00:00:00Z",
                    "evaluated_as_of": "2026-03-01T00:00:00Z",
                },
                "feature_drift": [],
                "performance": [],
                "coverage": {},
                "explanation_origin": "2025-11-09T00:00:00Z",
                "explanations": {},
            },
        },
        "evaluation": {
            "city": CITY,
            "dataset": "test-fixture",
            "run_id": "test-run",
            "domain": DOMAIN,
            "promotion": "blocked",
            "outputs": {
                "temperature_c": {
                    "test": {
                        "models": {
                            "seasonal_naive": {
                                "all": {"compared": 8, "common_scores": {"rmse": 2}}
                            },
                            "random_forest": {"all": {"compared": 8, "common_scores": {"rmse": 1}}},
                        }
                    }
                }
            },
        },
        "historical_analytics": {
            "city_id": CITY,
            "schema_version": 1,
            "dataset_version": "test-fixture",
            "data_class": "real",
            "series": {
                "temperature": {
                    "metric": "temperature_c",
                    "unit": "celsius",
                    "hours": ["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"],
                    "values": [1, None],
                    "provider": "open_meteo",
                    "source_kind": "reanalysis",
                    "source_ref": "era5",
                }
            },
        },
    }


@pytest.mark.parametrize(
    "path,value",
    [
        (("schema_version",), 2),
        (("domain",), "production"),
        (("promotion",), "champion"),
        (("source_link",), "javascript:alert(1)"),
        (("monitoring", "reference", "city_id"), "other-city"),
        (("evaluation", "run_id"), "other-run"),
        (("historical_analytics", "city_id"), "other-city"),
    ],
)
def test_review_rejects_wrong_identity_or_scope(review, path, value):
    assert validate_review(review, CITY) is not None
    edited = deepcopy(review)
    slot = edited
    for step in path[:-1]:
        slot = slot[step]
    slot[path[-1]] = value
    assert validate_review(edited, CITY) is None
    assert validate_review(review, "other-city") is None


def test_stock_live_routes_reuse_city_scoped_evidence(make_app, monkeypatch, review):
    calls: list[str] = []

    def evidence(self, city_id):
        calls.append(city_id)
        return review if city_id == CITY else None

    monkeypatch.setattr(LiveDashboardDataService, "get_review_evidence", evidence)
    at = make_app("live", CITY)
    for route, expected in (
        ("model_performance", "Historical model evaluation"),
        ("analytics", "ERA5 reanalysis history"),
        ("drift_monitoring", "Historical drift diagnostics"),
    ):
        goto(at, route)
        assert not at.exception
        assert expected in page_text(at)
        assert "Production promotion blocked" in page_text(at)
    assert calls == [CITY]
    london_id = next(
        city.city_id for city in create_service("live").list_cities() if city.name == "London"
    )
    selector = at.sidebar.selectbox(key="aw_sidebar_city")
    selector.select(london_id).run()
    assert not at.exception
    text = page_text(at)
    assert "London" in text and "Historical drift diagnostics" not in text
    assert "test-fixture" not in text
    assert calls == [CITY, london_id]
