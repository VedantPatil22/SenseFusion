"""Fault classifiers: one random forest per non-empty combination of sensor modalities.

Guards (guide 3.5, SECURITY_REVIEW S6 and S19):
- a classifier is fitted on train recordings only, and records which recordings it saw;
- it reads only its own modalities' feature columns, never metadata such as the filename speed;
- at run time it accepts only `ObservedFeatures`, never inferred ones.

Train with `python -m sensefusion.train`. (Not `-m sensefusion.models`: pickling from `__main__`
would store the class under the wrong module name and the saved models could not be loaded.)
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from sensefusion import artifacts, config, features
from sensefusion.types import ObservedFeatures

Combo = tuple[str, ...]
CLASSIFIERS_FILE = config.ARTIFACTS_DIR / "models" / "classifiers.joblib"
TRAINING_REPORT = config.ARTIFACTS_DIR / "models" / "classifiers.json"

# Small grid on purpose: few recordings, and the goal is a sound model, not a leaderboard score.
PARAM_GRID: list[dict[str, Any]] = [
    {"n_estimators": 300, "max_depth": depth, "min_samples_leaf": leaf, "max_features": mf}
    for depth in (None, 10)
    for leaf in (1, 4)
    for mf in ("sqrt", 0.3)
]


def combinations() -> list[Combo]:
    """All 7 non-empty modality combinations, single sensors first, in a fixed order."""
    mods = tuple(config.MODALITIES)
    return [c for r in range(1, len(mods) + 1) for c in itertools.combinations(mods, r)]


def combo_name(combo: Combo) -> str:
    return "+".join(combo)


def parse_combo(name: str) -> Combo:
    combo = tuple(name.split("+"))
    if combo not in combinations():
        raise ValueError(f"unknown sensor combination {name!r}")
    return combo


def _require_train_only(table: pd.DataFrame) -> None:
    splits = set(table["split"])
    if splits != {"train"}:
        raise ValueError(f"fitting is allowed on train rows only, got splits {sorted(splits)}")


class FaultClassifier:
    """Random forest for one sensor combination."""

    def __init__(self, combo: Combo, params: Mapping[str, Any], seed: int = config.RANDOM_SEED):
        self.combo = tuple(combo)
        self.params = dict(params)
        self.seed = seed
        self.feature_names = features.feature_names(self.combo)
        self.classes = list(config.CLASSES)
        self.trained_on: frozenset[str] = frozenset()
        self._model: RandomForestClassifier | None = None

    def fit(self, train: pd.DataFrame) -> FaultClassifier:
        _require_train_only(train)
        model = RandomForestClassifier(
            **self.params, class_weight="balanced", random_state=self.seed, n_jobs=-1
        )
        model.fit(train[self.feature_names].to_numpy(), train["class"].to_numpy())
        if list(model.classes_) != sorted(self.classes):
            raise ValueError(f"training data must contain all classes, got {model.classes_}")
        self._model = model
        self.trained_on = frozenset(train["path"])
        return self

    def _proba(self, x: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("classifier is not fitted")
        proba = self._model.predict_proba(x)
        order = [list(self._model.classes_).index(c) for c in self.classes]
        return proba[:, order]

    def predict_proba_table(self, table: pd.DataFrame) -> pd.DataFrame:
        """Offline path: probabilities for every row of a feature table (columns = classes)."""
        x = table[self.feature_names].to_numpy(dtype=float)
        return pd.DataFrame(self._proba(x), columns=self.classes, index=table.index)

    def predict_proba_observed(self, observed: Mapping[str, ObservedFeatures]) -> dict[str, float]:
        """Run-time path: accepts only observed features for exactly this combination."""
        for modality, bundle in observed.items():
            if not isinstance(bundle, ObservedFeatures):
                raise TypeError(
                    f"{modality}: classifier accepts observed features only, "
                    f"got {type(bundle).__name__}"
                )
        if set(observed) != set(self.combo):
            raise ValueError(
                f"modalities {sorted(observed)} do not match this classifier {self.combo}"
            )
        values: dict[str, float] = {}
        for modality in self.combo:
            values.update(observed[modality].values)  # keys are full names, as features.extract
        missing = [n for n in self.feature_names if n not in values]
        if missing:
            raise ValueError(f"missing features, e.g. {missing[:3]}")
        x = np.array([[values[n] for n in self.feature_names]], dtype=float)
        return dict(zip(self.classes, self._proba(x)[0].tolist(), strict=True))


def select_params(
    combo: Combo,
    train: pd.DataFrame,
    grid: Sequence[Mapping[str, Any]] = PARAM_GRID,
    n_splits: int = 5,
    seed: int = config.RANDOM_SEED,
) -> tuple[dict[str, Any], list[float]]:
    """Pick hyperparameters by grouped cross-validation inside the train recordings.

    Folds are grouped by recording, so windows of one recording never sit on both sides of a fold.
    Score: mean balanced accuracy. The tuning and test splits are not touched.
    """
    _require_train_only(train)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    y = train["class"].to_numpy()
    groups = train["path"].to_numpy()
    folds = list(cv.split(train, y, groups))
    scores = []
    for params in grid:
        fold_scores = []
        for fit_idx, val_idx in folds:
            clf = FaultClassifier(combo, params, seed).fit(train.iloc[fit_idx])
            pred = clf.predict_proba_table(train.iloc[val_idx]).idxmax(axis=1)
            fold_scores.append(balanced_accuracy_score(y[val_idx], pred))
        scores.append(float(np.mean(fold_scores)))
    return dict(grid[int(np.argmax(scores))]), scores


def save_classifiers(bank: Mapping[Combo, FaultClassifier], path: Path = CLASSIFIERS_FILE) -> None:
    """Save the bank; its hash goes into manifest.json (SECURITY_REVIEW S3, S4)."""
    artifacts.save_artifact(dict(bank), path)


def load_classifiers(path: Path = CLASSIFIERS_FILE) -> dict[Combo, FaultClassifier]:
    """Load the bank only after the manifest check in `artifacts.load_artifact`."""
    return artifacts.load_artifact(path)


def train_all(table: pd.DataFrame, seed: int = config.RANDOM_SEED) -> tuple[dict, dict]:
    """Select hyperparameters and fit one classifier per combination on the train split."""
    train = table[table["split"] == "train"]
    bank: dict[Combo, FaultClassifier] = {}
    report: dict[str, Any] = {"seed": seed, "train_recordings": int(train["path"].nunique())}
    for combo in combinations():
        start = time.perf_counter()
        best, scores = select_params(combo, train, seed=seed)
        bank[combo] = FaultClassifier(combo, best, seed).fit(train)
        report[combo_name(combo)] = {
            "params": best,
            "cv_balanced_accuracy": round(max(scores), 4),
            "cv_scores": [round(s, 4) for s in scores],
            "n_features": len(bank[combo].feature_names),
            "seconds": round(time.perf_counter() - start, 1),
        }
    return bank, report
