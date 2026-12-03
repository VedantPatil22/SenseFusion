"""Unit tests for sensefusion.models (classifiers per sensor combination).

Feature tables here are small random arrays built in the test (never saved, never used for results).
"""

import numpy as np
import pandas as pd
import pytest

from sensefusion import config, features, models
from sensefusion.types import InferredFeatures, ObservedFeatures

FAST = {"n_estimators": 20, "max_depth": 6, "min_samples_leaf": 1, "max_features": "sqrt"}


def _table(n_rec_per_class: int = 4, split: str = "train", seed: int = 0) -> pd.DataFrame:
    """Windows whose features shift with the class, so a model can learn something."""
    rng = np.random.default_rng(seed)
    names = features.feature_names()
    rows = []
    for k, cls in enumerate(config.CLASSES):
        for r in range(n_rec_per_class):
            for w in range(config.WINDOWS_PER_RECORDING):
                vals = rng.normal(loc=k, scale=0.3, size=len(names))
                rows.append(
                    {
                        "path": f"{cls}/{split}{r}.csv",
                        "class": cls,
                        "severity": "s",
                        "speed_hz": 10.0 * k,  # perfectly encodes the class: must never be used
                        "split": split,
                        "window": w,
                    }
                    | dict(zip(names, vals, strict=True))
                )
    return pd.DataFrame(rows)


def _observed(row: pd.Series, modalities) -> dict[str, ObservedFeatures]:
    out = {}
    for m in modalities:
        names = features.feature_names((m,))
        out[m] = ObservedFeatures(m, {n: float(row[n]) for n in names})
    return out


# --- combinations ------------------------------------------------------------------------------


def test_seven_non_empty_combinations_in_fixed_order():
    combos = models.combinations()
    assert len(combos) == 7
    assert len(set(combos)) == 7
    assert all(len(c) >= 1 for c in combos)
    assert tuple(config.MODALITIES) in combos
    assert models.combinations() == combos


def test_combination_name_is_readable_and_reversible():
    combo = ("vibration", "speed")
    assert models.combo_name(combo) == "vibration+speed"
    assert models.parse_combo("vibration+speed") == combo


# --- training guards ---------------------------------------------------------------------------


def test_classifier_uses_only_its_modalities_features():
    clf = models.FaultClassifier(("sound", "speed"), params=FAST).fit(_table())
    assert clf.feature_names == features.feature_names(("sound", "speed"))
    assert "speed_hz" not in clf.feature_names


def test_fit_refuses_any_non_train_rows():
    mixed = pd.concat([_table(), _table(split="test", seed=1)])
    with pytest.raises(ValueError, match="train"):
        models.FaultClassifier(("vibration",), params=FAST).fit(mixed)


def test_fit_records_the_training_recordings():
    table = _table()
    clf = models.FaultClassifier(("vibration",), params=FAST).fit(table)
    assert clf.trained_on == frozenset(table["path"])


# --- prediction --------------------------------------------------------------------------------


def test_predict_table_returns_probabilities_over_all_classes():
    clf = models.FaultClassifier(("vibration", "sound"), params=FAST).fit(_table())
    proba = clf.predict_proba_table(_table(split="tuning", seed=2))
    assert list(proba.columns) == list(config.CLASSES)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_predict_observed_matches_table_prediction():
    clf = models.FaultClassifier(("vibration", "speed"), params=FAST).fit(_table())
    row = _table(split="tuning", seed=3).iloc[0]
    from_obs = clf.predict_proba_observed(_observed(row, ("vibration", "speed")))
    from_table = clf.predict_proba_table(row.to_frame().T).iloc[0].to_dict()
    assert from_obs == pytest.approx(from_table)


def test_classifier_rejects_inferred_features():
    clf = models.FaultClassifier(("sound",), params=FAST).fit(_table())
    names = features.feature_names(("sound",))
    inferred = InferredFeatures(
        modality="sound",
        values=dict.fromkeys(names, 0.0),
        lower=dict.fromkeys(names, -1.0),
        upper=dict.fromkeys(names, 1.0),
        estimator="cross-sensor",
        sources=("vibration",),
    )
    with pytest.raises(TypeError, match="observed"):
        clf.predict_proba_observed({"sound": inferred})


def test_is_observed_accepts_only_observed_bundles():
    from sensefusion.types import is_observed

    names = features.feature_names(("sound",))
    assert is_observed(ObservedFeatures("sound", dict.fromkeys(names, 0.0)))
    inferred = InferredFeatures("sound", dict.fromkeys(names, 0.0), {}, {}, "history", ())
    assert not is_observed(inferred)
    assert not is_observed({"sound.rms": 0.0})


def test_classifier_requires_exactly_its_modalities():
    clf = models.FaultClassifier(("vibration", "sound"), params=FAST).fit(_table())
    row = _table(split="tuning").iloc[0]
    with pytest.raises(ValueError, match="modalities"):
        clf.predict_proba_observed(_observed(row, ("vibration",)))


# --- persistence -------------------------------------------------------------------------------


def test_save_and_load_give_identical_predictions(tmp_path):
    bank = {c: models.FaultClassifier(c, params=FAST).fit(_table()) for c in models.combinations()}
    path = tmp_path / "classifiers.joblib"
    models.save_classifiers(bank, path)
    loaded = models.load_classifiers(path)
    probe = _table(split="tuning", seed=4)
    for combo, clf in bank.items():
        pd.testing.assert_frame_equal(
            clf.predict_proba_table(probe), loaded[combo].predict_proba_table(probe)
        )


# --- hyperparameter search ---------------------------------------------------------------------


def test_param_search_uses_grouped_folds_on_train_only():
    table = _table(n_rec_per_class=5)
    grid = [FAST, FAST | {"max_depth": 3}]
    best, scores = models.select_params(("vibration",), table, grid=grid, n_splits=5, seed=0)
    assert best in grid
    assert len(scores) == len(grid)
    with pytest.raises(ValueError, match="train"):
        models.select_params(("vibration",), _table(split="tuning"), grid=grid, n_splits=5)
