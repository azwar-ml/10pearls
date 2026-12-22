"""Validate publishable files and prepare a source-only private review candidate."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath
from zipfile import ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
_ROOT_FILES = {
    ".env.example",
    ".streamlit/config.toml",
    "README.md",
    "pyproject.toml",
    "requirements-ci.in",
    "requirements-ci.lock",
    "requirements-cloud.lock",
    "requirements.txt",
    "scripts/run_dashboard.py",
    "docs/CLOUD_DEPLOYMENT.md",
}
_APP_SUFFIXES = {".py", ".css", ".svg", ".toml", ".txt", ".yaml", ".yml"}
_RESTRICTED_DIRS = {"artifacts", "data", "logs", ".venv", ".python-runtime", ".aws"}
_RESTRICTED_EXTENSIONS = {
    ".pem",
    ".key",
    ".pfx",
    ".p12",
    ".csv",
    ".parquet",
    ".feather",
    ".sqlite",
    ".sqlite3",
    ".joblib",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".onnx",
    ".ckpt",
    ".log",
}
_SECRET_KEYS = {"OPENWEATHER_API_KEY", "AQICN_API_TOKEN", "HOPSWORKS_API_KEY", "GROQ_API_KEY"}
_SECRET_SIGNATURE = re.compile(
    rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"
    rb"|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
    rb"|\bgh[pousr]_[A-Za-z0-9]{36}\b"
    rb"|\bgithub_pat_[A-Za-z0-9_]{80,}\b"
    rb"|\bgsk_[A-Za-z0-9]{52}\b"
    rb"|\bsk-proj-[A-Za-z0-9_-]{64,}\b"
)


def publishable_paths(root: Path) -> list[PurePosixPath]:
    """Include indexed files and local files eligible to add in a fresh repository."""
    output = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root
    )
    return sorted({PurePosixPath(name.decode("utf-8")) for name in output.split(b"\0") if name})


def _restricted(path: PurePosixPath) -> bool:
    name = path.name.lower()
    return (
        path.parts[0].lower() in _RESTRICTED_DIRS
        or path.suffix.lower() in _RESTRICTED_EXTENSIONS
        or (name.startswith(".env") and path.as_posix() != ".env.example")
        or name.startswith(("credentials.", "secrets."))
    )


def scan(root: Path, paths: list[PurePosixPath]) -> list[str]:
    findings = []
    for path in paths:
        local = root / path
        if local.is_symlink() or not local.resolve().is_relative_to(root.resolve()):
            findings.append(f"{path}: symlink or path outside the workspace")
        elif _restricted(path):
            findings.append(f"{path}: restricted file")
        elif local.is_file():
            for number, line in enumerate(local.read_bytes().splitlines(), 1):
                if _SECRET_SIGNATURE.search(line):
                    findings.append(f"{path}:{number}: credential signature")
    template = root / ".env.example"
    if template.is_file():
        assignments = dict(
            line.split("=", 1)
            for line in template.read_text(encoding="utf-8").splitlines()
            if "=" in line and not line.lstrip().startswith("#")
        )
        for key in sorted(_SECRET_KEYS):
            if key not in assignments or assignments[key].strip():
                findings.append(f".env.example: {key} must be present with an empty value")
    return findings


def _included(path: PurePosixPath) -> bool:
    return path.as_posix() in _ROOT_FILES or (
        path.parts[0] in {"src", "dashboard", "configs"}
        and path.suffix in _APP_SUFFIXES
        and not any(part.startswith(".") or part == "__pycache__" for part in path.parts)
    )


def _zip_entry(archive: ZipFile, name: str, data: bytes) -> None:
    entry = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    entry.create_system = 3
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, data)


def prepare(root: Path, paths: list[PurePosixPath], output: Path) -> str:
    """Produce a byte-identical zip from identical source inputs."""
    selected = [path for path in sorted(paths) if _included(path) and (root / path).is_file()]
    if not _ROOT_FILES.issubset({path.as_posix() for path in selected}):
        raise ValueError("Candidate is missing required source or configuration files.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_STORED) as archive:
        files = {}
        for path in selected:
            data = (root / path).read_bytes()
            files[path.as_posix()] = hashlib.sha256(data).hexdigest()
            _zip_entry(archive, path.as_posix(), data)
        manifest = {"profile": "private-review-source-only", "sha256": files}
        _zip_entry(
            archive, "release-manifest.json", (json.dumps(manifest, indent=2) + "\n").encode()
        )
    return hashlib.sha256(output.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="New ZIP path under the ignored artifacts folder"
    )
    args = parser.parse_args()
    paths = publishable_paths(ROOT)
    findings = scan(ROOT, paths)
    if findings:
        raise SystemExit("\n".join(findings))
    print(f"Scanned {len(paths)} publishable files for restricted paths and credential signatures.")
    if args.output:
        output = args.output.resolve()
        if output.suffix != ".zip" or not output.is_relative_to(ROOT / "artifacts"):
            parser.error("Output must be a ZIP under artifacts/.")
        print(f"Private source candidate SHA-256 {prepare(ROOT, paths, output)}")


if __name__ == "__main__":
    main()
