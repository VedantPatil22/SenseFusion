"""Cross-sensor reconstruction: estimate a missing sensor's summary features from healthy sensors.

One multi-output random forest per (target modality, source set): 3 targets x 3 source sets = 9
(guide 3.6). Estimates are **features, not waveforms**, and are returned as `InferredFeatures`,
which the fault classifier refuses as evidence.

Each estimator is assessed on the tuning split against the simplest alternative, the training
average. A feature it cannot predict better than that (skill <= 0) is reported as Unknown.
The history estimator (last healthy reading) is M2 work.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from sensefusion import config, features
from sensefusion.types import InferredFeatures, ObservedFeatures

Key = tuple[str, tuple[str, ...]]
DEFAULT_PARAMS: dict[str, Any] = {"n_estimators": 200, "min_samples_leaf": 2, "max_features": 0.5}


def estimator_keys() -> list[Key]:
    """All (target, sources) pairs: each target with every non-empty set of the other sensors."""
    keys = []
    mods = tuple(config.MODALITIES)
    for target in mods:
        others = tuple(m for m in mods if m != target)
        for r in range(1, len(others) + 1):
            keys.extend((target, combo) for combo in itertools.combinations(others, r))
    return keys


class CrossSensorEstimator:
    def __init__(
        self,
        target: str,
        sources: tuple[str, ...],
        params: Mapping[str, Any] = DEFAULT_PARAMS,
        seed: int = config.RANDOM_SEED,
    ):
        if target in sources:
            raise ValueError(f"sources {sources} must not include the target {target!r}")
        unknown = {target, *sources} - set(config.MODALITIES)
        if unknown:
            raise ValueError(f"unknown modalities {sorted(unknown)}")
        self.target = target
        self.sources = tuple(m for m in config.MODALITIES if m in sources)  # canonical order
        self.params = dict(params)
        self.seed = seed
        self.input_names = features.feature_names(self.sources)
        self.output_names = features.feature_names((target,))
        self.trained_on: frozenset[str] = frozenset()
        self.skill: dict[str, float] | None = None
        self.unknown_features: tuple[str, ...] = ()
        self._model: RandomForestRegressor | None = None
        self._train_mean: np.ndarray | None = None

    def fit(self, train: pd.DataFrame) -> CrossSensorEstimator:
        if set(train["split"]) != {"train"}:
            raise ValueError(f"fit on train rows only, got splits {sorted(set(train['split']))}")
        model = RandomForestRegressor(**self.params, random_state=self.seed, n_jobs=-1)
        y = train[self.output_names].to_numpy(float)
        model.fit(train[self.input_names].to_numpy(float), y.ravel() if y.shape[1] == 1 else y)
        self._model = model
        self._train_mean = train[self.output_names].to_numpy(float).mean(axis=0)
        self.trained_on = frozenset(train["path"])
        return self

    def _predict(self, x: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("estimator is not fitted")
        return self._model.predict(x).reshape(len(x), len(self.output_names))

    def predict_table(self, table: pd.DataFrame) -> pd.DataFrame:
        pred = self._predict(table[self.input_names].to_numpy(float))
        return pd.DataFrame(pred, columns=self.output_names, index=table.index)

    def assess(self, tuning: pd.DataFrame) -> dict[str, float]:
        """Skill per feature on tuning rows: 1 - MAE(estimator) / MAE(training average)."""
        if set(tuning["split"]) != {"tuning"}:
            raise ValueError(f"assess on tuning rows only, got {sorted(set(tuning['split']))}")
        truth = tuning[self.output_names].to_numpy(float)
        mae_model = np.abs(self.predict_table(tuning).to_numpy() - truth).mean(axis=0)
        mae_mean = np.abs(self._train_mean - truth).mean(axis=0)
        skill = 1.0 - mae_model / np.maximum(mae_mean, 1e-12)
        self.skill = dict(zip(self.output_names, skill.round(6).tolist(), strict=True))
        self.unknown_features = tuple(n for n, s in self.skill.items() if s <= 0.0)
        return self.skill

    def estimate(self, observed: Mapping[str, ObservedFeatures]) -> InferredFeatures:
        """Inferred features of the target from observed features of exactly the source sensors."""
        if self.skill is None:
            raise RuntimeError("estimator must be assessed on tuning data before use")
        for modality, bundle in observed.items():
            if not isinstance(bundle, ObservedFeatures):
                raise TypeError(
                    f"{modality}: estimator accepts observed features only, "
                    f"got {type(bundle).__name__}"
                )
        if set(observed) != set(self.sources):
            raise ValueError(f"needs exactly {self.sources}, got {sorted(observed)}")
        values: dict[str, float] = {}
        for m in self.sources:
            values.update(observed[m].values)
        x = np.array([[values[n] for n in self.input_names]], dtype=float)
        pred = self._predict(x)[0]
        out = {
            n: (float("nan") if n in self.unknown_features else float(v))
            for n, v in zip(self.output_names, pred, strict=True)
        }
        label = (
            "Unknown" if len(self.unknown_features) == len(self.output_names) else "Verify manually"
        )
        return InferredFeatures(
            modality=self.target,
            values=out,
            lower={},
            upper={},
            estimator="cross-sensor",
            sources=self.sources,
            label=label,
            unknown_features=self.unknown_features,
        )


def train_estimators(table: pd.DataFrame) -> dict[Key, CrossSensorEstimator]:
    """Fit all 9 estimators on train rows and assess them on tuning rows."""
    train = table[table["split"] == "train"]
    tuning = table[table["split"] == "tuning"]
    bank = {}
    for target, sources in estimator_keys():
        est = CrossSensorEstimator(target, sources).fit(train)
        est.assess(tuning)
        bank[(target, sources)] = est
    return bank
