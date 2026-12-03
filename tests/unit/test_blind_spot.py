"""Unit tests for the Blind Spot Map data (evaluate.blind_spot_map) and its takeaways."""

import pytest

from sensefusion import config, evaluate, models
from tests.unit.test_calibration import fitted  # noqa: F401  (module fixture)


def test_map_has_a_cell_for_every_condition_and_sensor_combination(fitted):  # noqa: F811
    table, clfs, _, calib = fitted
    bsm = evaluate.blind_spot_map(table, clfs, calib, split="tuning")
    assert bsm["split"] == "tuning"
    assert set(bsm["cells"]) == {models.combo_name(c) for c in models.combinations()}
    for combo, by_class in bsm["cells"].items():
        assert set(by_class) == set(config.CLASSES), combo
        for cell in by_class.values():
            total = cell["singled_out"] + cell["confident_wrong"] + cell["refused"]
            assert total == pytest.approx(1.0), combo
            assert cell["recordings"] == 5 and cell["windows"] == 25


def test_map_refuses_the_locked_test_split(fitted):  # noqa: F811
    table, clfs, _, calib = fitted
    with pytest.raises(PermissionError):
        evaluate.blind_spot_map(table, clfs, calib, split="test")


def test_takeaways_name_every_tied_best_set():
    same = {c: {"singled_out": 0.8, "confident_wrong": 0.0, "refused": 0.2} for c in config.CLASSES}
    text = " ".join(
        evaluate.blind_spot_takeaways({"cells": {"vibration": same, "vibration+sound": same}})
    )
    assert "vibration, vibration+sound" in text and "tied" in text


def test_takeaways_name_the_best_and_worst_cells():
    cells = {
        "speed": {
            c: {"singled_out": 0.0, "confident_wrong": 0.0, "refused": 1.0} for c in config.CLASSES
        },
        "vibration": {
            c: {"singled_out": 0.9, "confident_wrong": 0.1, "refused": 0.0} for c in config.CLASSES
        },
    }
    cells["vibration"]["normal"] = {"singled_out": 0.4, "confident_wrong": 0.6, "refused": 0.0}
    text = " ".join(evaluate.blind_spot_takeaways({"cells": cells})).lower()
    assert "speed" in text and "refuses" in text  # never sure from speed alone
    assert "vibration" in text and "normal" in text  # the worst confident-wrong cell
