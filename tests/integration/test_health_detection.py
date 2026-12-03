"""Integration: detection-rate evaluation on one real calibration recording."""

import pytest

from sensefusion import artifacts, data, evaluate, train

pytestmark = pytest.mark.usefixtures("require_data")


def test_health_detection_runs_on_real_recording_and_catches_disconnects():
    if not train.HEALTH_FILE.exists():
        pytest.skip("health reference not built yet (run: python -m sensefusion.train)")
    ref = artifacts.load_artifact(train.HEALTH_FILE)
    splits = data.load_splits()
    one = splits[splits["split"] == "calibration"].head(1)
    rep = evaluate.health_detection(ref, one)
    assert rep["recordings"] == 1
    for modality, scenarios in rep["rates"].items():
        assert scenarios["disconnect"]["flagged"] == 1.0, modality
        assert scenarios["clean"]["windows"] == 5
        assert scenarios["replay"]["windows"] == 4  # the first window has nothing to replay


def test_health_detection_refuses_the_test_split():
    with pytest.raises(PermissionError):
        evaluate.health_detection(None, data.load_splits(), split="test")
