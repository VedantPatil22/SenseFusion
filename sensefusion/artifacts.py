"""Saving and loading trained artifacts with integrity checks (SECURITY_REVIEW S3).

Every saved file is listed in `manifest.json` next to it, with its SHA-256, size and the
fingerprint of the feature code it was built with. Loading refuses a file with no manifest entry,
a hash mismatch, or a stale fingerprint, because joblib (pickle) can run code while loading.
The manifest is committed to git; the binaries are not (S4).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib

from sensefusion import dataset


class ArtifactIntegrityError(RuntimeError):
    """A model file is missing its manifest, was modified, or was built from other feature code."""


def manifest_path(path: Path) -> Path:
    return Path(path).with_name("manifest.json")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_artifact(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    mpath = manifest_path(path)
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    manifest.setdefault("files", {})
    fingerprint = dataset.code_fingerprint()
    if manifest.get("feature_fingerprint") not in (None, fingerprint):
        manifest["files"] = {}  # older entries were built with other feature code
    manifest["feature_fingerprint"] = fingerprint
    manifest["files"][path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_artifact(path: Path) -> Any:
    """Load only after checking the file against manifest.json.

    Stops swapped, corrupted or stale files. Does not stop someone who can rewrite both the binary
    and the manifest; the committed manifest in git is the reference for that.
    """
    path = Path(path)
    mpath = manifest_path(path)
    if not mpath.exists():
        raise ArtifactIntegrityError(f"no manifest next to {path.name}; refusing to load")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    entry = manifest.get("files", {}).get(path.name)
    if entry is None:
        raise ArtifactIntegrityError(f"{path.name} is not listed in the manifest")
    if not path.exists():
        raise ArtifactIntegrityError(f"{path.name} is listed in the manifest but missing")
    if sha256(path) != entry["sha256"]:
        raise ArtifactIntegrityError(f"{path.name}: hash does not match the manifest")
    if manifest.get("feature_fingerprint") != dataset.code_fingerprint():
        raise ArtifactIntegrityError(
            "artifacts were built with different feature code; retrain: python -m sensefusion.train"
        )
    return joblib.load(path)
