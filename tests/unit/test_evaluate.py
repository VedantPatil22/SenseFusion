"""Unit tests for sensefusion.evaluate: gap-filling baselines and test-set protection."""

import numpy as np
import pandas as pd
import pytest

from sensefusion import config, evaluate, features, models, reconstruct


def _frame() -> pd.DataFrame:
    names = features.feature_names()
    return pd.DataFrame([dict.fromkeys(names, 5.0), dict.fromkeys(names, 7.0)])


def test_zero_fill_replaces_only_missing_modalities():
    out = evaluate.fill_missing(_frame(), missing=("sound",), how="zero")
    sound = features.feature_names(("sound",))
    vib = features.feature_names(("vibration",))
    assert (out[sound] == 0.0).all().all()
    assert (out[vib].to_numpy() == _frame()[vib].to_numpy()).all()


def test_mean_fill_uses_given_training_means():
    means = pd.Series(1.5, index=features.feature_names())
    out = evaluate.fill_missing(_frame(), missing=("speed",), how="mean", train_means=means)
    assert (out[features.feature_names(("speed",))] == 1.5).all().all()


def test_mean_fill_requires_training_means():
    with pytest.raises(ValueError, match="train_means"):
        evaluate.fill_missing(_frame(), missing=("speed",), how="mean")


def test_fill_missing_does_not_modify_its_input():
    frame = _frame()
    evaluate.fill_missing(frame, missing=("sound",), how="zero")
    assert (frame.to_numpy() != 0).all()


def test_scores_reports_balanced_accuracy_and_macro_f1():
    y = np.array(["a", "a", "b", "b"])
    s = evaluate.scores(y, np.array(["a", "b", "b", "b"]))
    assert s["balanced_accuracy"] == pytest.approx(0.75)
    assert 0 < s["macro_f1"] < 1
    assert s["windows"] == 4


def _split_table(split: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = features.feature_names()
    rows = []
    for k, cls in enumerate(config.CLASSES):
        for r in range(5):
            for w in range(2):
                rows.append(
                    {
                        "path": f"{cls}/{split}{r}.csv",
                        "class": cls,
                        "severity": "s",
                        "speed_hz": 30.0,
                        "split": split,
                        "window": w,
                    }
                    | dict(zip(names, rng.normal(k, 0.3, len(names)), strict=True))
                )
    return pd.DataFrame(rows)


def test_evaluate_split_reports_every_combination_and_baseline():
    table = pd.concat([_split_table("train", 0), _split_table("tuning", 1)], ignore_index=True)
    params = {"n_estimators": 10, "max_depth": 4, "min_samples_leaf": 1, "max_features": "sqrt"}
    bank = {
        c: models.FaultClassifier(c, params).fit(table[table["split"] == "train"])
        for c in models.combinations()
    }
    report = evaluate.evaluate_split(table, bank, "tuning")
    assert report["recordings"] == 20
    assert set(report["per_combination"]) == {models.combo_name(c) for c in models.combinations()}
    assert len(report["baselines"]) == 6  # every combination except all three sensors
    for b in report["baselines"].values():
        assert {"zero_fill", "mean_fill", "remaining_sensors_model"} <= set(b)
    with pytest.raises(PermissionError):
        evaluate.evaluate_split(table, bank, "test")


def test_reconstruction_report_compares_with_training_average():
    table = pd.concat(
        [_split_table("train", 0), _split_table("calibration", 1), _split_table("tuning", 2)],
        ignore_index=True,
    )
    est = reconstruct.CrossSensorEstimator("sound", ("vibration",), {"n_estimators": 10})
    est.fit(table[table["split"] == "train"]).assess(table[table["split"] == "tuning"])
    rep = evaluate.reconstruction_report({("sound", ("vibration",)): est}, table)
    entry = rep["estimators"]["sound<-vibration"]
    assert rep["split"] == "calibration"
    assert entry["normalised_mae_estimator"] < entry["normalised_mae_training_average"]
    with pytest.raises(PermissionError):
        evaluate.reconstruction_report({}, table, split="test")


def test_evaluation_refuses_the_test_split():
    with pytest.raises(PermissionError, match="frozen"):
        evaluate.check_split_allowed("test")
    evaluate.check_split_allowed("tuning")  # allowed
