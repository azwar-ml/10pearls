"""Opt-in live tests; normal pytest and CI make no network requests."""

import os

import pytest

from agentweather.data.connectivity import PROVIDERS, local_settings, run_probes


@pytest.mark.live
@pytest.mark.skipif(os.getenv("AGENTWEATHER_LIVE_TESTS") != "1", reason="live checks are opt-in")
@pytest.mark.parametrize("provider", PROVIDERS)
def test_live_provider(provider):
    selected = os.getenv("AGENTWEATHER_LIVE_PROVIDER")
    if selected != provider:
        pytest.skip("select one provider using AGENTWEATHER_LIVE_PROVIDER")
    results = run_probes(local_settings(), [provider])
    if all(row.status == "skipped" for row in results):
        pytest.skip("provider credentials or enablement missing")
    assert all(row.status == "verified" for row in results), [
        (row.capability, row.error_category) for row in results if row.status != "verified"
    ]
