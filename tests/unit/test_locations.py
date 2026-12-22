import httpx
import pytest

from agentweather.core.http import JsonTransport, ProviderError
from agentweather.locations.geocoding import Geocoder
from agentweather.locations.registry import LocalCityRegistry
from agentweather.schemas.cities import OnboardingStatus

CITIES = [
    ("Lahore", "PK", 31.52, 74.35, "Asia/Karachi"),
    ("London", "GB", 51.50, -0.12, "Europe/London"),
    ("New York", "US", 40.71, -74.01, "America/New_York"),
    ("Dubai", "AE", 25.20, 55.27, "Asia/Dubai"),
    ("東京", "JP", 35.68, 139.69, "Asia/Tokyo"),
    ("Toronto", "CA", 43.65, -79.38, "America/Toronto"),
    ("Sydney", "AU", -33.87, 151.21, "Australia/Sydney"),
]


def _geocoder(payload, timezone_at=None):
    def handler(request):
        if request.url.path.endswith("direct"):
            assert request.url.params.get("q")
        return httpx.Response(200, json=payload)

    return Geocoder(
        JsonTransport(httpx.Client(transport=httpx.MockTransport(handler))),
        "example",
        timezone_at=timezone_at,
    )


@pytest.mark.parametrize("name,country,latitude,longitude,timezone", CITIES)
def test_global_fixtures_with_real_timezone(name, country, latitude, longitude, timezone):
    geocoder = _geocoder(
        [{"name": name, "country": country, "state": "region", "lat": latitude, "lon": longitude}],
    )
    (city,) = geocoder.search(name, country.lower())
    assert city.city_name == name and city.timezone == timezone and city.region == "region"
    assert geocoder.reverse(latitude, longitude)[0].city_id == city.city_id


def test_ambiguous_disambiguation_and_registry():
    rows = [
        {"name": "London", "country": "GB", "lat": 51.5, "lon": 0},
        {"name": "London", "country": "CA", "lat": 42.98, "lon": -81.23},
    ]
    geo = _geocoder(rows, lambda **_: "Europe/London")
    uk, canada = geo.search("London")
    assert uk.city_id != canada.city_id
    assert geo.search("London", "CA") == [canada]
    registry = LocalCityRegistry(1)
    first = registry.register(uk)
    assert registry.register(uk) is first and first.created_at.utcoffset().total_seconds() == 0
    second = registry.register(canada)
    assert second.onboarding_status == OnboardingStatus.PENDING
    registry.set_status(uk.city_id, OnboardingStatus.VALIDATING_SOURCES)
    with pytest.raises(ValueError, match="verified"):
        registry.set_status(uk.city_id, OnboardingStatus.READY)
    registry.set_active(uk.city_id, True)
    with pytest.raises(ValueError, match="limit"):
        registry.set_active(canada.city_id, True)
    registry.set_active(uk.city_id, False)
    assert registry.set_active(canada.city_id, True).active
    assert registry.list_active()[0].city_id == canada.city_id
    assert registry.get(canada.city_id).onboarding_status == OnboardingStatus.PENDING


def test_invalid_location_and_empty_response():
    geo = _geocoder([])
    assert geo.search("Unknown") == []
    with pytest.raises(ValueError):
        geo.reverse(100, 0)
    with pytest.raises(ValueError):
        geo.search("London", "ZZZ")
    with pytest.raises(ProviderError):
        _geocoder([{}]).search("Toronto")
