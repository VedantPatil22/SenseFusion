"""SECURITY_REVIEW S3 and S4: model files are hash-checked before loading and kept out of git."""

import json
from pathlib import Path

import pandas as pd
import pytest

from sensefusion import config, models
from tests.unit.test_models import FAST, _table


@pytest.fixture
def saved(tmp_path) -> Path:
    bank = {c: models.FaultClassifier(c, params=FAST).fit(_table()) for c in models.combinations()}
    path = tmp_path / "classifiers.joblib"
    models.save_classifiers(bank, path)
    return path


def test_save_writes_a_manifest_with_hash_and_feature_fingerprint(saved):
    manifest = json.loads(models.manifest_path(saved).read_text(encoding="utf-8"))
    entry = manifest["files"][saved.name]
    assert len(entry["sha256"]) == 64
    assert entry["bytes"] == saved.stat().st_size
    assert manifest["feature_fingerprint"] == models.dataset.code_fingerprint()


def test_load_rejects_a_modified_file(saved):
    data = bytearray(saved.read_bytes())
    data[len(data) // 2] ^= 0xFF
    saved.write_bytes(bytes(data))
    with pytest.raises(models.ArtifactIntegrityError, match="hash"):
        models.load_classifiers(saved)


def test_load_rejects_a_file_without_manifest(saved):
    models.manifest_path(saved).unlink()
    with pytest.raises(models.ArtifactIntegrityError, match="manifest"):
        models.load_classifiers(saved)


def test_load_rejects_models_built_with_different_feature_code(saved, monkeypatch):
    monkeypatch.setattr(models.dataset, "code_fingerprint", lambda: "different")
    with pytest.raises(models.ArtifactIntegrityError, match="retrain"):
        models.load_classifiers(saved)


def test_verified_load_still_round_trips(saved):
    loaded = models.load_classifiers(saved)
    probe = _table(split="tuning", seed=4)
    assert isinstance(loaded[("vibration",)].predict_proba_table(probe), pd.DataFrame)


def test_model_binaries_are_ignored_by_git_but_manifest_is_not():
    rules = (config.ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "artifacts/models/*.joblib" in rules
    assert not any(r.strip() in {"artifacts/", "artifacts/models/"} for r in rules)
