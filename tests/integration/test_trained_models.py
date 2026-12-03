"""Integration tests on the trained classifier bank.

Skipped until the models exist (`python -m sensefusion.train`).
"""

import pytest

from sensefusion import artifacts, config, data, features, models, reconstruct, train

pytestmark = pytest.mark.usefixtures("require_data")


@pytest.fixture(scope="module")
def bank():
    if not models.CLASSIFIERS_FILE.exists():
        pytest.skip("classifiers not trained yet (run: python -m sensefusion.train)")
    return models.load_classifiers()


def test_bank_loads_from_a_fresh_process_and_has_all_combinations(bank):
    assert set(bank) == set(models.combinations())
    assert all(type(clf).__module__ == "sensefusion.models" for clf in bank.values())


def test_models_were_trained_on_train_recordings_only(bank):
    splits = data.load_splits()
    train_paths = set(splits.loc[splits["split"] == "train", "path"])
    for combo, clf in bank.items():
        assert clf.trained_on == train_paths, combo


def test_models_read_only_their_own_modality_features(bank):
    for combo, clf in bank.items():
        assert clf.feature_names == features.feature_names(combo)


def _load_or_skip(path):
    if not path.exists():
        pytest.skip(f"{path.name} not built yet (run: python -m sensefusion.train)")
    return artifacts.load_artifact(path)


def test_health_thresholds_were_learned_from_train_and_tuning_only():
    ref = _load_or_skip(train.HEALTH_FILE)
    splits = data.load_splits()
    allowed = set(splits.loc[splits["split"].isin(["train", "tuning"]), "path"])
    assert ref.fitted_on == allowed
    assert set(splits.loc[splits["split"] == "train", "class"]) == set(config.CLASSES)


def test_all_nine_estimators_trained_on_train_and_assessed():
    bank = _load_or_skip(train.RECONSTRUCT_FILE)
    splits = data.load_splits()
    train_paths = set(splits.loc[splits["split"] == "train", "path"])
    assert set(bank) == set(reconstruct.estimator_keys())
    for key, est in bank.items():
        assert est.trained_on == train_paths, key
        assert est.skill is not None, key
