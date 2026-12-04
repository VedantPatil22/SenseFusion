"""Design freeze and the test-set lock (guide 5; SECURITY_REVIEW S6, S13, S23).

Before the test set is used, `write_freeze` records the git commit and SHA-256 hashes of everything
that decides an answer: the decision-making modules, the split file and the trained models'
manifest. `test_unlocked` opens the test split only if the project still matches that record, and
logs every opening with a reason and a timestamp. A design change after seeing test results
therefore cannot happen silently: the lock refuses until the freeze is renewed, and the run log
shows that it was.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from sensefusion import config

# Modules whose code decides what the system answers. UI, replay, evaluation and training scripts
# are not part of the design (training outputs are covered by the model manifest).
DESIGN_FILES = tuple(
    config.PACKAGE_DIR / f"{name}.py"
    for name in (
        "config",
        "data",
        "features",
        "types",
        "health",
        "consistency",
        "models",
        "reconstruct",
        "uncertainty",
        "decision",
        "recovery",
        "engine",
    )
)
SPLITS_FILE = config.SPLITS_FILE
MANIFEST_FILE = config.ARTIFACTS_DIR / "models" / "manifest.json"
FREEZE_FILE = config.RESULTS_DIR / "freeze.json"
RUN_LOG = config.RESULTS_DIR / "test_runs.json"

_unlocked = False


def _sha256(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        # Normalise line endings so a checkout on another OS hashes the same.
        digest.update(Path(path).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _current() -> dict[str, str]:
    return {
        "design_sha256": _sha256(*DESIGN_FILES),
        "splits_sha256": _sha256(SPLITS_FILE),
        "models_manifest_sha256": _sha256(MANIFEST_FILE),
    }


def write_freeze() -> dict[str, str]:
    record = {
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        **_current(),
    }
    FREEZE_FILE.parent.mkdir(parents=True, exist_ok=True)
    FREEZE_FILE.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def read_freeze() -> dict[str, str] | None:
    if not FREEZE_FILE.exists():
        return None
    return json.loads(FREEZE_FILE.read_text(encoding="utf-8"))


def check_freeze() -> list[str]:
    """What has changed since the freeze (empty list: nothing)."""
    record = read_freeze()
    if record is None:
        return ["no freeze recorded"]
    labels = {
        "design_sha256": "design code",
        "splits_sha256": "split file",
        "models_manifest_sha256": "trained models",
    }
    now = _current()
    return [f"{labels[k]} changed since the freeze" for k in labels if record.get(k) != now[k]]


def is_unlocked() -> bool:
    return _unlocked


@contextmanager
def test_unlocked(reason: str):
    """Open the test split for one evaluation run, if the project still matches the freeze."""
    global _unlocked
    if read_freeze() is None:
        raise PermissionError(
            "no design freeze recorded: run `python -m sensefusion.evaluate --freeze` first"
        )
    problems = check_freeze()
    if problems:
        raise PermissionError("test split stays locked: " + "; ".join(problems))
    log = json.loads(RUN_LOG.read_text(encoding="utf-8")) if RUN_LOG.exists() else []
    log.append(
        {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "reason": reason,
        }
    )
    RUN_LOG.parent.mkdir(parents=True, exist_ok=True)
    RUN_LOG.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    _unlocked = True
    try:
        yield
    finally:
        _unlocked = False
