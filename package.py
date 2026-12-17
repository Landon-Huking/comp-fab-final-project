"""Zip the add-on for Blender: python package.py -> comp_fab_slicing.zip

The wheels listed in blender_manifest.toml are downloaded from PyPI into .wheels/ (kept as a
cache, not committed) and bundled in the zip, so the zip installs on its own."""
import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

root = Path(__file__).parent
skip_dirs = {".git", "venv", ".venv", "__pycache__", ".vscode"}
skip_suffixes = {".txt", ".zip", ".pyc"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_wheels():
    """Download every wheel the manifest lists that is not in .wheels/ yet, checked by sha256."""
    # The quoted .whl paths of the manifest's wheels list (no tomllib before Python 3.11).
    manifest = (root / "blender_manifest.toml").read_text()
    releases = {}
    for wheel in re.findall(r'"([^"]+\.whl)"', manifest):
        path = root / wheel
        if path.is_file():
            continue
        # Wheel file names are <name>-<version>-<tags>.whl
        match = re.match(r"([^-]+)-([^-]+)-", path.name)
        if not match:
            sys.exit(f"Cannot read the package and version from {path.name}")
        name, version = match.groups()
        if (name, version) not in releases:
            url = f"https://pypi.org/pypi/{name}/{version}/json"
            with urllib.request.urlopen(url) as response:
                releases[name, version] = {file["filename"]: file for file in json.load(response)["urls"]}
        release = releases[name, version].get(path.name)
        if release is None:
            sys.exit(f"{path.name} is not on PyPI ({name} {version})")
        print(f"Downloading {path.name} ({release['size'] / 2**20:.0f} MB)")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(release["url"], partial)
        if sha256(partial) != release["digests"]["sha256"]:
            partial.unlink()
            sys.exit(f"{path.name} failed its sha256 check")
        partial.replace(path)


fetch_wheels()
with zipfile.ZipFile(root / "comp_fab_slicing.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if (path.is_file() and path.name not in {"package.py", ".gitignore"}
                and path.suffix not in skip_suffixes | {".part"} and not skip_dirs & set(rel.parts)):
            zf.write(path, rel)
