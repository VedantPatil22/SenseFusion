"""Unit tests for sensefusion.uncertainty.

Split-conformal ranges and class-conditional fault sets.
"""

import math

import numpy as np
import pytest

from sensefusion import uncertainty

CLASSES = ("a", "b", "c")


# --- the conformal quantile on small known examples (required test, guide 6) -----------------


def test_quantile_with_nine_scores_at_90_percent_is_the_largest():
    # n = 9 -> k = ceil(10 * 0.9) = 9 -> the 9th smallest
    assert uncertainty.conformal_quantile(np.arange(1, 10), 0.9) == 9


def test_quantile_with_nineteen_scores_at_90_percent_is_the_eighteenth():
    # n = 19 -> k = ceil(20 * 0.9) = 18
    assert uncertainty.conformal_quantile(np.arange(1, 20)[::-1], 0.9) == 18


def test_quantile_is_infinite_when_too_few_scores():
    # n = 8 -> k = ceil(9 * 0.9) = 9 > 8 -> no finite range: Unknown
    assert math.isinf(uncertainty.conformal_quantile(np.arange(8), 0.9))


def test_quantile_does_not_suffer_from_float_rounding():
    # (9 + 1) * 0.9 is 9.000000000000002 in floating point; naive ceil would give 10 > n
    assert math.isfinite(uncertainty.conformal_quantile(np.ones(9), 0.9))


# --- calibration window choice -------------------------------------------------------------------


def test_one_calibration_window_per_recording_deterministic():
    paths = [f"r{i}.csv" for i in range(20)]
    a = uncertainty.calibration_windows(paths, n_windows=5, seed=1)
    b = uncertainty.calibration_windows(paths, n_windows=5, seed=1)
    assert a == b
    assert set(a) == set(paths)
    assert all(0 <= w < 5 for w in a.values())
    assert len(set(a.values())) > 1  # not always the same window


# --- fault sets ----------------------------------------------------------------------------------


def test_class_thresholds_use_score_one_minus_true_probability():
    y = ["a"] * 9
    p_true = [0.9, 0.8, 0.95, 0.7, 0.85, 0.99, 0.6, 0.75, 0.9]
    thr = uncertainty.class_thresholds(y, p_true, CLASSES, level=0.9)
    # scores 1 - p: the 9th smallest of 9 is the largest, 0.4
    assert thr["a"] == pytest.approx(0.4)


def test_class_with_too_few_calibration_recordings_is_always_kept():
    thr = uncertainty.class_thresholds(["a"] * 9 + ["b"] * 3, [0.9] * 12, CLASSES, level=0.9)
    assert math.isinf(thr["b"])  # only 3 recordings
    assert math.isinf(thr["c"])  # none at all
    fs = uncertainty.fault_set({"a": 0.98, "b": 0.01, "c": 0.01}, thr)
    assert fs == ("a", "b", "c")


def test_fault_set_keeps_classes_whose_score_is_within_threshold():
    thr = {"a": 0.3, "b": 0.3, "c": 0.3}
    assert uncertainty.fault_set({"a": 0.8, "b": 0.15, "c": 0.05}, thr) == ("a",)
    assert uncertainty.fault_set({"a": 0.72, "b": 0.71, "c": 0.0}, thr) == ("a", "b")
    assert uncertainty.fault_set({"a": 0.4, "b": 0.3, "c": 0.3}, thr) == ()


# --- feature ranges ------------------------------------------------------------------------------


def test_feature_range_half_width_and_level_change():
    errs = uncertainty.FeatureErrors({"f": np.arange(1, 20, dtype=float)})  # n = 19
    assert errs.half_width("f", 0.9) == 18
    assert errs.half_width("f", 0.8) == 16  # k = ceil(20 * 0.8) = 16
    assert math.isinf(errs.half_width("f", 0.97))  # k = ceil(20 * 0.97) = 20 > 19


def test_alpha_limits_follow_the_calibration_count():
    lo, hi = uncertainty.alpha_bounds(n=19)
    assert lo == pytest.approx(1 / 20)  # smallest alpha with a finite quantile
    assert hi == pytest.approx(0.3)
