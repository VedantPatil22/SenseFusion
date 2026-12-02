"""Integration tests on the real MaFaulDa subset: sampling rate, splits file and feature table."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from sensefusion import config, data, dataset, features

pytestmark = pytest.mark.usefixtures("require_data")


@pytest.fixture(scope="module")
def splits() -> pd.DataFrame:
    return data.load_splits()


def test_committed_splits_match_config_and_subset(splits):
    subset = data.load_subset()
    assert set(splits["path"]) == set(subset["path"])
    assert splits["path"].is_unique
    for cls, group in splits.groupby("class"):
        assert Counter(group["split"]) == config.SPLIT_COUNTS, cls


def test_committed_splits_are_reproducible(splits):
    pd.testing.assert_frame_equal(data.make_splits(data.load_subset()), splits)


@pytest.mark.parametrize(
    "rel_path",
    [
        "normal/12.288.csv",
        "normal/61.44.csv",
        "imbalance/35g/34.4064.csv",
        "vertical-misalignment/1.90mm/40.3456.csv",
    ],
)
def test_sampling_rate_matches_tachometer(rel_path):
    """With the configured sampling rate, tachometer speed must match the speed in the filename.

    At 50 kHz every recording reads ~2.4% slow (= 50/51.2); at 51.2 kHz they agree within ~1%.
    """
    rec = data.load_recording(config.DATA_DIR / rel_path)
    tach = rec[:, [config.COLUMNS.index("tachometer")]]
    measured = features.speed_features(tach)["rotation_hz"]
    nominal = float(rel_path.rsplit("/", 1)[1].removesuffix(".csv"))
    assert measured == pytest.approx(nominal, rel=0.01)


def test_feature_table_shape_and_cleanliness():
    table = dataset.build_feature_table(limit_per_class=2)
    assert len(table) == 2 * len(config.CLASSES) * config.WINDOWS_PER_RECORDING
    feats = table[dataset.feature_columns(table)]
    assert list(feats.columns) == features.feature_names()
    assert np.isfinite(feats.to_numpy()).all()


def test_feature_columns_exclude_all_metadata():
    table = dataset.build_feature_table(limit_per_class=1)
    cols = dataset.feature_columns(table)
    for meta in ("class", "severity", "speed_hz", "path", "split", "window"):
        assert meta not in cols
    assert all(c.split(".")[0] in config.MODALITIES for c in cols)
