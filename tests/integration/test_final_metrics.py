"""Integration tests on results/metrics.json, the one-time test-set evaluation (Phase 6)."""

import json

import pytest

from sensefusion import config, freeze

METRICS = config.RESULTS_DIR / "metrics.json"
SECTIONS = (
    "classification",
    "recording_level",
    "uncertainty",
    "blind_spot",
    "health",
    "consistency",
    "reconstruction",
    "history",
    "timing",
)


@pytest.fixture(scope="module")
def metrics() -> dict:
    if not METRICS.exists():
        pytest.skip("final evaluation not run yet (python -m sensefusion.evaluate --final)")
    return json.loads(METRICS.read_text(encoding="utf-8"))


def test_metrics_carry_provenance_that_matches_the_freeze(metrics):
    record = freeze.read_freeze()
    assert record is not None
    prov = metrics["provenance"]
    for key in ("design_sha256", "splits_sha256", "models_manifest_sha256", "git_commit"):
        assert prov["freeze"][key] == record[key], key
    assert prov["evaluated_at"]


def test_every_section_is_present_and_on_the_test_split(metrics):
    for section in SECTIONS:
        assert section in metrics, section
    assert metrics["split"] == "test"
    assert metrics["recordings"] == config.SPLIT_COUNTS["test"] * len(config.CLASSES)
    assert metrics["classification"]["split"] == "test"
    assert metrics["uncertainty"]["split"] == "test"
    assert metrics["blind_spot"]["split"] == "test"
    assert metrics["health"]["split"] == "test"


def test_recording_level_results_are_reported_next_to_window_level(metrics):
    rec = metrics["recording_level"]["vibration+sound+speed"]
    assert rec["recordings"] == metrics["recordings"]
    assert 0.0 <= rec["accuracy"] <= 1.0


def test_test_runs_are_logged(metrics):
    log = json.loads(freeze.RUN_LOG.read_text(encoding="utf-8"))
    assert log and all(r["reason"] and r["at"] for r in log)
