"""Uncertainty (guide 3.7): split-conformal feature ranges and class-conditional fault sets.

Both use the conformal quantile: with n calibration scores, the threshold is the k-th smallest,
k = ceil((n + 1) * level). If k > n there are too few scores for that level, and the result is
infinite: an Unknown range, or a class that is always kept in the fault set.

Calibration uses **one randomly chosen window per calibration recording** (fixed seed), because the
windows of a recording are strongly related. These are per-feature ranges, not a joint guarantee,
and coverage holds only if new data resembles the calibration data; coverage is measured, never
promised.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from sensefusion import config, consistency, models
from sensefusion.types import ObservedFeatures

MAX_ALPHA = 0.3  # never shrink ranges below 70% nominal level during adaptation
# History estimate: last healthy reading of the same sensor. A 5-window recording calibrates gaps of
# 1 to 4 windows; anything older is Unknown (guide 3.7: beyond calibrated ages show Unknown).
MAX_HISTORY_AGE = 4


def conformal_quantile(scores: Sequence[float] | np.ndarray, level: float) -> float:
    """k-th smallest score, k = ceil((n + 1) * level); infinite when k > n."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = math.ceil(round((n + 1) * level, 9))  # round: (9 + 1) * 0.9 is 9.000000000000002
    if n == 0 or k > n:
        return math.inf
    return float(s[k - 1])


def alpha_bounds(n: int) -> tuple[float, float]:
    """Range of alpha (1 - level) the calibration count supports: k <= n needs alpha >= 1/(n+1)."""
    return 1.0 / (n + 1), MAX_ALPHA


def calibration_windows(paths: Sequence[str], n_windows: int, seed: int) -> dict[str, int]:
    """One window index per recording, chosen at random with a fixed seed."""
    rng = np.random.default_rng(seed)
    return {p: int(rng.integers(n_windows)) for p in sorted(paths)}


def class_thresholds(
    y_true: Sequence[str], p_true: Sequence[float], classes: Sequence[str], level: float
) -> dict[str, float]:
    """Per-class threshold on score = 1 - probability of the true class."""
    y = np.asarray(y_true)
    scores = 1.0 - np.asarray(p_true, dtype=float)
    return {c: conformal_quantile(scores[y == c], level) for c in classes}


def fault_set(proba: Mapping[str, float], thresholds: Mapping[str, float]) -> tuple[str, ...]:
    """Classes whose score 1 - p is within their threshold, in the thresholds' class order."""
    return tuple(c for c, t in thresholds.items() if 1.0 - proba[c] <= t + 1e-12)


@dataclass
class FeatureErrors:
    """Absolute calibration errors per feature for one estimator."""

    errors: dict[str, np.ndarray]

    def half_width(self, feature: str, level: float) -> float:
        return conformal_quantile(self.errors[feature], level)

    @property
    def n(self) -> int:
        return min((len(v) for v in self.errors.values()), default=0)


@dataclass
class Calibration:
    """Everything fitted on calibration (ranges, fault-set thresholds) and tuning (the rest)."""

    level: float
    window_choice: dict[str, int]
    feature_errors: dict[Any, FeatureErrors]
    class_thresholds: dict[tuple[str, ...], dict[str, float]]
    consistency_thresholds: dict[Any, float]
    separation: dict[str, list[tuple[str, tuple[str, ...]]]]
    fitted_on: frozenset[str] = field(default_factory=frozenset)
    # History estimate (guide 3.6-3.7): errors by target and gap age, and tuning errors that choose
    # between history, other sensors and the training average, feature by feature.
    history_errors: dict[tuple[str, int], FeatureErrors] = field(default_factory=dict)
    history_tuning_mae: dict[tuple[str, int], dict[str, float]] = field(default_factory=dict)
    cross_tuning_mae: dict[Any, dict[str, float]] = field(default_factory=dict)
    average_tuning_mae: dict[str, dict[str, float]] = field(default_factory=dict)

    def half_widths(self, key, alpha: Mapping[str, float] | None = None) -> dict[str, float]:
        errs = self.feature_errors[key]
        level = self.level
        return {
            f: errs.half_width(f, 1.0 - alpha[f] if alpha and f in alpha else level)
            for f in errs.errors
        }


def _observed_bundles(row: pd.Series, modalities: Sequence[str]) -> dict[str, ObservedFeatures]:
    from sensefusion import features

    return {
        m: ObservedFeatures(m, {n: float(row[n]) for n in features.feature_names((m,))})
        for m in modalities
    }


def fit_calibration(
    table: pd.DataFrame,
    classifiers: Mapping[tuple[str, ...], models.FaultClassifier],
    estimators: Mapping[Any, Any],
    level: float = config.CONFORMAL_LEVEL,
    seed: int = config.RANDOM_SEED,
    consistency_false_alarm: float = 0.02,
) -> Calibration:
    """Fit ranges and fault-set thresholds on calibration rows; consistency thresholds and the
    sensor-suggestion table on tuning rows. Never touches train or test rows."""
    cal_all = table[table["split"] == "calibration"]
    tuning = table[table["split"] == "tuning"]
    choice = calibration_windows(
        sorted(cal_all["path"].unique()), config.WINDOWS_PER_RECORDING, seed
    )
    cal = cal_all[cal_all["window"] == cal_all["path"].map(choice)]

    feature_errors = {}
    for key, est in estimators.items():
        err = (est.predict_table(cal) - cal[est.output_names]).abs()
        feature_errors[key] = FeatureErrors({c: np.sort(err[c].to_numpy()) for c in err.columns})

    thresholds = {}
    for combo, clf in classifiers.items():
        proba = clf.predict_proba_table(cal)
        p_true = proba.to_numpy()[np.arange(len(cal)), [clf.classes.index(c) for c in cal["class"]]]
        thresholds[combo] = class_thresholds(cal["class"], p_true, clf.classes, level)

    calib = Calibration(
        level=level,
        window_choice=choice,
        feature_errors=feature_errors,
        class_thresholds=thresholds,
        consistency_thresholds={},
        separation={},
        fitted_on=frozenset(cal["path"]),
    )

    # Consistency thresholds: score distribution of clean tuning windows; allow ~2% false alarms.
    for key, est in estimators.items():
        half = calib.half_widths(key)
        estimates = est.predict_table(tuning)
        scores = [
            consistency.score(
                {c: float(tuning.at[i, c]) for c in est.output_names},
                {
                    c: float(estimates.at[i, c]) if c not in est.unknown_features else math.nan
                    for c in est.output_names
                },
                half,
            )
            for i in tuning.index
        ]
        finite = [s for s in scores if math.isfinite(s)]
        calib.consistency_thresholds[key] = (
            float(np.quantile(finite, 1 - consistency_false_alarm)) if finite else math.inf
        )

    _fit_history(calib, table, estimators, seed)

    # Sensor-suggestion table: tuning fault sets for every sensor combination.
    for combo, clf in classifiers.items():
        proba = clf.predict_proba_table(tuning)
        calib.separation[models.combo_name(combo)] = [
            (cls, fault_set(proba.loc[i].to_dict(), thresholds[combo]))
            for i, cls in zip(tuning.index, tuning["class"], strict=True)
        ]
    return calib


def _recording_matrix(rows: pd.DataFrame, names: list[str]) -> dict[str, np.ndarray]:
    """Per recording: windows x features, in window order."""
    out = {}
    for path, group in rows.groupby("path"):
        out[path] = group.sort_values("window")[names].to_numpy(dtype=float)
    return out


def _fit_history(calib: Calibration, table: pd.DataFrame, estimators, seed: int) -> None:
    """History errors by gap age (calibration: one random pair per recording) and the tuning errors
    of history, cross-sensor estimates and the training average, per feature."""
    from sensefusion import features

    cal = table[table["split"] == "calibration"]
    tuning = table[table["split"] == "tuning"]
    train = table[table["split"] == "train"]
    for m in config.MODALITIES:
        names = features.feature_names((m,))
        cal_rec = _recording_matrix(cal, names)
        tun_rec = _recording_matrix(tuning, names)
        means = train[names].mean().to_numpy()
        truth = tuning[names].to_numpy(dtype=float)
        avg = np.abs(truth - means).mean(axis=0)
        calib.average_tuning_mae[m] = dict(zip(names, avg.tolist(), strict=True))
        for age in range(1, MAX_HISTORY_AGE + 1):
            rng = np.random.default_rng(seed + age)
            errs = []
            for path in sorted(cal_rec):
                mat = cal_rec[path]
                start = int(rng.integers(len(mat) - age))
                errs.append(np.abs(mat[start + age] - mat[start]))
            errs = np.array(errs)
            calib.history_errors[(m, age)] = FeatureErrors(
                {n: np.sort(errs[:, i]) for i, n in enumerate(names)}
            )
            pairs = [np.abs(mat[age:] - mat[:-age]) for mat in tun_rec.values() if len(mat) > age]
            mae = np.concatenate(pairs).mean(axis=0)
            calib.history_tuning_mae[(m, age)] = dict(zip(names, mae.tolist(), strict=True))
    for key, est in estimators.items():
        err = (est.predict_table(tuning) - tuning[est.output_names]).abs().mean()
        calib.cross_tuning_mae[key] = {c: float(err[c]) for c in est.output_names}
