import hashlib
import json
from pathlib import Path, PurePosixPath
from runpy import run_path
from zipfile import ZipFile

tool = run_path(str(Path(__file__).resolve().parents[2] / "scripts/prepare_release.py"))


def test_release_scan_reports_paths_without_credential_values(tmp_path):
    credential = "ghp_" + "x" * 36
    (tmp_path / "app.py").write_text(f"key = {credential}", encoding="utf-8")
    (tmp_path / ".env.example").write_text(
        "OPENWEATHER_API_KEY=invalid\nAQICN_API_TOKEN=\nHOPSWORKS_API_KEY=\nGROQ_API_KEY=\n",
        encoding="utf-8",
    )
    paths = list(map(PurePosixPath, ["app.py", ".env.example", "artifacts/model.pkl"]))
    findings = tool["scan"](tmp_path, paths)
    assert findings == [
        "app.py:1: credential signature",
        "artifacts/model.pkl: restricted file",
        ".env.example: OPENWEATHER_API_KEY must be present with an empty value",
    ]
    assert credential not in repr(findings)


def test_release_candidate_is_reproducible_and_excludes_private_files(tmp_path):
    paths = sorted(map(PurePosixPath, tool["_ROOT_FILES"]))
    for path in paths:
        local = tmp_path / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(path.as_posix(), encoding="utf-8")
    private = PurePosixPath("artifacts/private.json")
    (tmp_path / private.parent).mkdir()
    (tmp_path / private).write_text("private", encoding="utf-8")
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    assert tool["prepare"](tmp_path, [*paths, private], first) == tool["prepare"](
        tmp_path, paths, second
    )
    with ZipFile(first) as archive:
        manifest = json.loads(archive.read("release-manifest.json"))
        assert set(manifest["sha256"]) == {path.as_posix() for path in paths}
        for name, digest in manifest["sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
