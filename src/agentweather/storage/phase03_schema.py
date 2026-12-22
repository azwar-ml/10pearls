"""Review-only server-side Feature View revisions for classified training data."""

import hashlib
import json
from dataclasses import replace

from agentweather.schemas.cities import is_synthetic_city
from agentweather.storage.phase02_schema import (
    FEATURE_VALUES,
    OBSERVATION_HISTORY,
    TARGET_EVALUATION,
    View,
)

CLASSIFICATION = {"data_class": "string", "reference_id": "string", "dataset_version": "string"}
APPROVED_REFERENCE = "open_meteo_era5"
APPROVED_CITY_IDS = ("ow-2232adbc036f53fd6a87dda3",)


def _classified_view(base: View) -> View:
    table = replace(
        base.table,
        version=base.table.version + 1,
        keys=(*base.table.keys, "dataset_version"),
        columns=base.table.columns | CLASSIFICATION,
    )
    return replace(base, table=table, version=2, columns=(*base.columns, *CLASSIFICATION))


REAL_VIEWS = tuple(map(_classified_view, (OBSERVATION_HISTORY, FEATURE_VALUES, TARGET_EVALUATION)))


def real_view_query(spec: View, group):
    """Attach positive filters to the stored view definition, before registration."""
    if spec not in REAL_VIEWS or (group.name, group.version) != (
        spec.table.name,
        spec.table.version,
    ):
        raise ValueError("expected a classified Feature Group")
    return (
        group.select(list(spec.columns))
        .filter(group["data_class"] == "real")
        .filter(group["reference_id"] == APPROVED_REFERENCE)
        .filter(group["city_id"].isin(list(APPROVED_CITY_IDS)))
    )


def validate_classified_rows(rows, *, city_id: str, dataset_version: str) -> list[dict]:
    """Defend the application boundary when a caller supplies raw SQL or SDK rows."""
    if city_id not in APPROVED_CITY_IDS or is_synthetic_city(city_id) or not dataset_version:
        raise ValueError("expected a non-fixture city and a dataset version")
    batch = list(rows)
    if any(
        row.get("city_id") != city_id
        or row.get("data_class") != "real"
        or row.get("reference_id") != APPROVED_REFERENCE
        or row.get("dataset_version") != dataset_version
        for row in batch
    ):
        raise ValueError("unclassified or mixed training rows")
    return batch


def review_plan() -> dict:
    """Emit the exact proposal without connecting to Hopsworks or provisioning."""
    proposal = {
        "status": "approval_required",
        "groups_and_views": [
            {
                "group": spec.table.name,
                "group_version": spec.table.version,
                "group_storage": "offline_hudi",
                "primary_key": spec.table.keys,
                "event_time": spec.table.time,
                "columns": spec.table.columns,
                "view": spec.name,
                "view_version": spec.version,
                "projection": spec.columns,
                "labels": spec.labels,
                "filters": {
                    "data_class": "real",
                    "reference_id": APPROVED_REFERENCE,
                    "city_id_in": APPROVED_CITY_IDS,
                },
            }
            for spec in REAL_VIEWS
        ],
    }
    encoded = json.dumps(proposal, sort_keys=True).encode()
    return proposal | {"proposal_id": hashlib.sha256(encoded).hexdigest()[:16]}
