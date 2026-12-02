"""Unit tests for sensefusion.data: loading, validation, splits and windows."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from sensefusion import config, data

COUNTS = {"train": 4, "tuning": 1, "calibration": 2, "test": 2}  # 9 per class, small and fast


def _subset(n_per_class: int = 9, severities: tuple[str, ...] = ("a", "b", "c")) -> pd.DataFrame:
    rows = []
    for cls in config.CLASSES:
        for i in range(n_per_class):
            sev = "none" if cls == "normal" else severities[i % len(severities)]
            rows.append(
                {"class": cls, "severity": sev, "speed_hz": 10.0 + i, "path": f"{cls}/{i}.csv"}
            )
    return pd.DataFrame(rows)


# --- splits -----------------------------------------------------------------------------------


def test_split_counts_per_class_are_exact():
    splits = data.make_splits(_subset(), counts=COUNTS, seed=1)
    for cls, group in splits.groupby("class"):
        assert Counter(group["split"]) == COUNTS, cls


def test_no_recording_in_two_splits():
    splits = data.make_splits(_subset(), counts=COUNTS, seed=1)
    assert splits["path"].is_unique
    assert set(splits["split"]) == set(COUNTS)


def test_splits_are_deterministic_for_a_seed_and_change_with_seed():
    a = data.make_splits(_subset(), counts=COUNTS, seed=1)
    b = data.make_splits(_subset(), counts=COUNTS, seed=1)
    c = data.make_splits(_subset(), counts=COUNTS, seed=2)
    pd.testing.assert_frame_equal(a, b)
    assert not a["split"].equals(c["split"])


def test_small_splits_are_spread_across_severities():
    splits = data.make_splits(_subset(), counts=COUNTS, seed=1)
    imb = splits[splits["class"] == "imbalance"]
    # test and calibration each have 2 recordings -> 2 different severities
    for name in ("test", "calibration"):
        assert imb.loc[imb["split"] == name, "severity"].nunique() == 2
    # train covers every severity
    assert imb.loc[imb["split"] == "train", "severity"].nunique() == 3


def test_small_splits_are_spread_across_speed():
    splits = data.make_splits(_subset(), counts=COUNTS, seed=1).merge(
        _subset()[["path", "speed_hz"]], on="path"
    )
    for cls, group in splits.groupby("class"):
        median = group["speed_hz"].median()
        for name in ("test", "calibration"):
            speeds = group.loc[group["split"] == name, "speed_hz"]
            # 2 recordings: one from the slower half and one from the faster half
            assert speeds.min() <= median <= speeds.max(), (cls, name, list(speeds))


def test_extra_recordings_go_to_train():
    splits = data.make_splits(_subset(n_per_class=11), counts=COUNTS, seed=1)
    normal = splits[splits["class"] == "normal"]
    assert (normal["split"] == "train").sum() == COUNTS["train"] + 2


def test_too_few_recordings_raises():
    with pytest.raises(ValueError, match="needs 9"):
        data.make_splits(_subset(n_per_class=8), counts=COUNTS, seed=1)


def test_splits_roundtrip_through_csv(tmp_path):
    splits = data.make_splits(_subset(), counts=COUNTS, seed=1)
    path = tmp_path / "splits.csv"
    data.save_splits(splits, path)
    pd.testing.assert_frame_equal(data.load_splits(path), splits)


# --- loading and validation --------------------------------------------------------------------


def _write_csv(path, array):
    np.savetxt(path, array, delimiter=",", fmt="%.6f")


def test_load_recording_returns_float32_samples_by_channels(tmp_path):
    arr = np.random.default_rng(0).normal(size=(120, len(config.COLUMNS)))
    _write_csv(tmp_path / "r.csv", arr)
    out = data.load_recording(tmp_path / "r.csv", expected_samples=120)
    assert out.dtype == np.float32
    assert out.shape == (120, len(config.COLUMNS))
    np.testing.assert_allclose(out, arr, atol=1e-5)


def test_load_recording_rejects_wrong_column_count(tmp_path):
    _write_csv(tmp_path / "r.csv", np.zeros((120, 7)))
    with pytest.raises(data.RecordingError, match="columns"):
        data.load_recording(tmp_path / "r.csv", expected_samples=120)


def test_load_recording_rejects_wrong_length(tmp_path):
    _write_csv(tmp_path / "r.csv", np.zeros((100, len(config.COLUMNS))))
    with pytest.raises(data.RecordingError, match="samples"):
        data.load_recording(tmp_path / "r.csv", expected_samples=120)


def test_load_recording_rejects_non_finite_values(tmp_path):
    arr = np.zeros((120, len(config.COLUMNS)))
    arr[5, 3] = np.nan
    _write_csv(tmp_path / "r.csv", arr)
    with pytest.raises(data.RecordingError, match="non-finite"):
        data.load_recording(tmp_path / "r.csv", expected_samples=120)


def test_load_recording_missing_file_raises(tmp_path):
    with pytest.raises(data.RecordingError, match="not found"):
        data.load_recording(tmp_path / "nope.csv")


# --- windows -----------------------------------------------------------------------------------


def test_windows_are_non_overlapping_and_in_order():
    rec = np.arange(20 * 2, dtype=np.float32).reshape(20, 2)
    wins = data.windows(rec, window_samples=5)
    assert wins.shape == (4, 5, 2)
    np.testing.assert_array_equal(wins.reshape(20, 2), rec)


def test_windows_drop_incomplete_tail():
    rec = np.zeros((23, 2), dtype=np.float32)
    assert data.windows(rec, window_samples=5).shape == (4, 5, 2)
