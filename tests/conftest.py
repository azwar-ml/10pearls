"""Opt-in workspace scratch for restricted Windows test runs."""

import os
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

import pytest


@pytest.fixture
def tmp_path(request):
    if os.name != "nt" or os.environ.get("AGENTWEATHER_WORKSPACE_TEST_TMP") != "1":
        yield request.getfixturevalue("tmp_path_factory").mktemp("test")
        return
    workspace = Path(__file__).resolve().parents[1]
    root = workspace / "artifacts" / "workspace-test-tmp"
    if root.resolve() != root:
        raise ValueError("redirected test scratch location")
    root.mkdir(parents=True, exist_ok=True)
    directory = root / uuid4().hex
    directory.mkdir()
    try:
        yield directory
    finally:
        if root.resolve() != root or directory.resolve() != directory:
            raise ValueError("unexpected test scratch location")
        rmtree(directory)
