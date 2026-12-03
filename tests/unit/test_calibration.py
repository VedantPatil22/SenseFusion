"""Unit tests for uncertainty.fit_calibration and evaluate.uncertainty_report (synthetic tables)."""

import math

import numpy as np
import pandas as pd
import pytest

from sensefusion import config, evaluate, features, models, reconstruct, uncertainty


def _table(split: str, n_rec: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = features.feature_names()
    rows = []
    for k, cls in enumerate(config.CLASSES):
        for r in range(n_rec):
            for w in range(config.WINDOWS_PER_RECORDING):
                state = k + rng.normal(0, 0.4)
                rows.append(
                    {
                        "path": f"{cls}/{split}{r}.csv",
                        "class": cls,
                        "severity": "s",
                        "speed_hz": 30.0,
                        "split": split,
                        "window": w,
                    }
                    | {n: state + rng.normal(0, 0.2) for n in names}
                )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def fitted():
    table = pd.concat(
        [
            _table("train", 6, 0),
            _table("tuning", 5, 1),
            _table("calibration", 9, 2),
            _table("test", 3, 3),
        ],
        ignore_index=True,
    )
    train = table[table["split"] == "train"]
    tuning = table[table["split"] == "tuning"]
    params = {"n_estimators": 20, "max_depth": 5, "min_samples_leaf": 1, "max_features": "sqrt"}
    clfs = {c: models.FaultClassifier(c, params).fit(train) for c in models.combinations()}
    ests = {}
    for key in reconstruct.estimator_keys():
        est = reconstruct.CrossSensorEstimator(*key, params={"n_estimators": 20}).fit(train)
        est.assess(tuning)
        ests[key] = est
    return table, clfs, ests, uncertainty.fit_calibration(table, clfs, ests)


def test_calibration_uses_one_window_per_calibration_recording_only(fitted):
    table, _, _, calib = fitted
    cal_paths = set(table.loc[table["split"] == "calibration", "path"])
    assert calib.fitted_on == cal_paths
    assert set(calib.window_choice) == cal_paths


def test_every_classifier_has_finite_thresholds_with_nine_per_class(fitted):
    _, clfs, _, calib = fitted
    assert set(calib.class_thresholds) == set(clfs)
    for thr in calib.class_thresholds.values():
        assert all(math.isfinite(t) for t in thr.values())  # 9 calibration recordings per class


def test_every_estimator_has_ranges_and_a_consistency_threshold(fitted):
    _, _, ests, calib = fitted
    assert set(calib.feature_errors) == set(ests)
    assert set(calib.consistency_thresholds) == set(ests)
    assert all(e.n == 36 for e in calib.feature_errors.values())


def test_history_errors_are_calibrated_per_target_and_age(fitted):
    _, _, _, calib = fitted
    ages = range(1, uncertainty.MAX_HISTORY_AGE + 1)
    assert set(calib.history_errors) == {(m, a) for m in config.MODALITIES for a in ages}
    assert all(e.n == 36 for e in calib.history_errors.values())  # one pair per recording
    assert set(calib.history_tuning_mae) == set(calib.history_errors)
    assert set(calib.cross_tuning_mae) == set(calib.feature_errors)
    assert set(calib.average_tuning_mae) == set(config.MODALITIES)


def test_uncertainty_report_measures_coverage_on_tuning(fitted):
    table, clfs, ests, calib = fitted
    rep = evaluate.uncertainty_report(table, clfs, ests, calib)
    assert rep["split"] == "tuning"
    full = rep["fault_sets"]["vibration+sound+speed"]
    rates = full["single_correct"] + full["single_wrong"] + full["refused"]
    assert rates == pytest.approx(1.0)
    assert 0.0 <= full["coverage"] <= 1.0
    assert set(rep["ranges"]) == {f"{t}<-{'+'.join(s)}" for t, s in ests}
    with pytest.raises(PermissionError):
        evaluate.uncertainty_report(table, clfs, ests, calib, split="test")
