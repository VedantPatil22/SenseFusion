"""Unit tests for the design freeze and the test-set lock.

Guide section 5; SECURITY_REVIEW S6, S13, S23.
"""

import json

import pytest

from sensefusion import evaluate, freeze


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A tiny stand-in project: one design module, a split file and a model manifest."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "engine.py").write_text("RULE = 1\n", encoding="utf-8")
    splits = tmp_path / "splits.csv"
    splits.write_text("path,split\na.csv,test\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"files": {"m.joblib": {"sha256": "abc"}}}', encoding="utf-8")
    monkeypatch.setattr(freeze, "DESIGN_FILES", (pkg / "engine.py",))
    monkeypatch.setattr(freeze, "SPLITS_FILE", splits)
    monkeypatch.setattr(freeze, "MANIFEST_FILE", manifest)
    monkeypatch.setattr(freeze, "FREEZE_FILE", tmp_path / "freeze.json")
    monkeypatch.setattr(freeze, "RUN_LOG", tmp_path / "test_runs.json")
    monkeypatch.setattr(freeze, "git_commit", lambda: "deadbeef")
    return pkg, splits, manifest


def test_freeze_records_hashes_of_design_split_and_models(project):
    record = freeze.write_freeze()
    saved = json.loads(freeze.FREEZE_FILE.read_text(encoding="utf-8"))
    assert saved == record
    assert record["git_commit"] == "deadbeef"
    for key in ("design_sha256", "splits_sha256", "models_manifest_sha256", "frozen_at"):
        assert record[key]


def test_unchanged_project_matches_the_freeze(project):
    freeze.write_freeze()
    assert freeze.check_freeze() == []


@pytest.mark.parametrize("what", ["design", "split", "models"])
def test_any_change_after_the_freeze_is_detected(project, what):
    pkg, splits, manifest = project
    freeze.write_freeze()
    if what == "design":
        (pkg / "engine.py").write_text("RULE = 2\n", encoding="utf-8")
    elif what == "split":
        splits.write_text("path,split\na.csv,train\n", encoding="utf-8")
    else:
        manifest.write_text('{"files": {"m.joblib": {"sha256": "xyz"}}}', encoding="utf-8")
    problems = freeze.check_freeze()
    assert len(problems) == 1 and what in problems[0]


def test_no_freeze_means_no_test_run(project):
    with pytest.raises(PermissionError, match="freeze"), freeze.test_unlocked("unit test"):
        pass


def test_test_split_stays_locked_outside_an_unlocked_run(project):
    with pytest.raises(PermissionError):
        evaluate.check_split_allowed("test")
    freeze.write_freeze()
    with freeze.test_unlocked("unit test"):
        evaluate.check_split_allowed("test")  # allowed inside
    with pytest.raises(PermissionError):
        evaluate.check_split_allowed("test")  # locked again afterwards


def test_every_test_run_is_logged(project):
    freeze.write_freeze()
    with freeze.test_unlocked("first look"):
        pass
    with freeze.test_unlocked("second look"):
        pass
    log = json.loads(freeze.RUN_LOG.read_text(encoding="utf-8"))
    assert [r["reason"] for r in log] == ["first look", "second look"]
    assert all(r["git_commit"] == "deadbeef" and r["at"] for r in log)


def test_a_changed_design_refuses_to_unlock(project):
    pkg, _, _ = project
    freeze.write_freeze()
    (pkg / "engine.py").write_text("RULE = 3\n", encoding="utf-8")
    with (
        pytest.raises(PermissionError, match="changed since the freeze"),
        freeze.test_unlocked("after a change"),
    ):
        pass
