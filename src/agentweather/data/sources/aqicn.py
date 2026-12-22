"""AQICN station search and reported indices. Records are not persisted."""

from datetime import UTC, datetime, timedelta
from math import asin, cos, radians, sin, sqrt
from urllib.parse import quote

from pydantic import ValidationError

from agentweather.core.http import ErrorCategory, JsonTransport, ProviderError, invalid_response
from agentweather.data.sources.records import (
    SourceRecord,
    aware_utc,
    nonnegative_measurements,
    object_payload,
    record,
)
from agentweather.schemas.cities import City, Coordinates
from agentweather.schemas.weather import AqiScale, SourceKind


class StationUnavailable(ProviderError):
    """A provider response or station failed an explicit usability check."""

    def __init__(self, reason: str, **evidence: str | float):
        super().__init__(ErrorCategory.UNAVAILABLE)
        self.evidence = {"reason": reason, **evidence}


class AQICN:
    def __init__(
        self,
        http: JsonTransport,
        token: str,
        *,
        max_distance_km: float = 50,
        max_age: timedelta = timedelta(hours=6),
    ):
        if max_distance_km <= 0 or max_age <= timedelta(0):
            raise ValueError("station limits must be positive")
        self.http = http
        self.token = token
        self.max_distance_km = max_distance_km
        self.max_age = max_age

    def city_feed(self, city: City, *, as_of: datetime) -> SourceRecord:
        return self._feed(city, quote(city.name, safe=""), as_of)

    def coordinate_feed(self, city: City, *, as_of: datetime) -> SourceRecord:
        return self._feed(city, f"geo:{city.latitude};{city.longitude}", as_of)

    def station_feed(self, city: City, station_id: int, *, as_of: datetime) -> SourceRecord:
        if station_id < 1:
            raise ValueError("expected a positive AQICN station ID")
        return self._feed(city, f"@{station_id}", as_of)

    def _feed(self, city: City, path: str, as_of: datetime) -> SourceRecord:
        cutoff = aware_utc(as_of)
        payload = object_payload(
            self.http.request(
                "GET",
                f"https://api.waqi.info/feed/{path}/",
                endpoint="aqicn.station",
                params={"token": self.token},
            )
        )
        if payload.get("status") == "error":
            message = str(payload.get("data", "")).lower()
            if "token" in message or "key" in message:
                raise ProviderError(ErrorCategory.AUTHENTICATION)
            if any(term in message for term in ("quota", "rate limit", "too many", "overusage")):
                raise ProviderError(ErrorCategory.RATE_LIMIT)
            detail = message.strip()
            known = {"unknown station", "no data", "unknown city", "no station found"}
            raise StationUnavailable(
                "provider_error",
                api_status="error",
                provider_detail=detail if detail in known else "unrecognized",
            )
        if payload.get("status") != "ok":
            raise invalid_response()
        data = object_payload(payload.get("data"))
        station = object_payload(data.get("city"))
        try:
            lat, lon = station["geo"]
            point = Coordinates(latitude=lat, longitude=lon)
            stamp = aware_utc(datetime.fromisoformat(object_payload(data.get("time"))["iso"]))
        except (KeyError, TypeError, ValueError, ValidationError):
            raise invalid_response() from None
        distance = _distance(city, point)
        age = cutoff - stamp
        evidence = {
            "api_status": "ok",
            "distance_km": round(distance, 2),
            "age_hours": round(age.total_seconds() / 3600, 2),
        }
        if distance > self.max_distance_km:
            raise StationUnavailable("station_outside_radius", **evidence)
        if age < timedelta(0):
            raise StationUnavailable("future_observation", **evidence)
        if age > self.max_age:
            raise StationUnavailable("stale_observation", **evidence)
        if data.get("idx") is None:
            raise StationUnavailable("missing_station_id", **evidence)
        if data.get("aqi") in (None, "-"):
            raise StationUnavailable("missing_aqi", **evidence)
        individual = {
            key: object_payload(value).get("v")
            for key, value in object_payload(data.get("iaqi", {})).items()
            if key in {"pm25", "pm10", "o3", "no2", "so2", "co"}
        }
        providers = data.get("attributions", [])
        if not isinstance(providers, list):
            raise invalid_response()
        attribution = ["World Air Quality Index Project"]
        attribution.extend(
            name
            for entry in providers
            if isinstance(name := object_payload(entry).get("name"), str)
            and name not in attribution
        )
        return record(
            city_id=city.city_id,
            provider="aqicn",
            source_ref="station_feed",
            source_kind=SourceKind.STATION_MEASUREMENT,
            source_at=stamp,
            valid_at=stamp,
            retrieved_at=datetime.now(UTC),
            aqi=data["aqi"],
            aqi_scale=AqiScale.AQICN_REPORTED,
            station_id=str(data["idx"]),
            station_coordinates=point,
            attribution=attribution,
            dominant_pollutant=data.get("dominentpol"),
            pollutant_indices=nonnegative_measurements(individual, set(individual)),
        )

    def fetch_live(self, city: City, *, as_of: datetime):
        return [self.coordinate_feed(city, as_of=as_of).observation()]

    def fetch_history(self, city: City, *, start: datetime, end: datetime):
        raise ProviderError(ErrorCategory.UNAVAILABLE)


def _distance(city: City, station: Coordinates) -> float:
    lat0, lat1 = radians(city.latitude), radians(station.latitude)
    delta_lon = radians(station.longitude - city.longitude)
    haversine = sin((lat1 - lat0) / 2) ** 2 + cos(lat0) * cos(lat1) * sin(delta_lon / 2) ** 2
    return 12742 * asin(sqrt(min(1, haversine)))
