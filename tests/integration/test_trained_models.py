"""Integration tests on the trained classifier bank.

Skipped until the models exist (`python -m sensefusion.train`).
"""

import pytest

from sensefusion import data, features, models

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
