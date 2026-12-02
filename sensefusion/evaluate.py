"""Evaluation and baselines.

Phase 2 scope: tuning split only. The test split stays locked until the design is frozen
(guide 5: "freeze all choices before running the test set"); `check_split_allowed` enforces it.

Baselines (guide 5):
  (a) zero-fill: missing sensor's features set to 0, then the 3-sensor model
  (b) mean-fill: missing sensor's features set to the training mean, then the 3-sensor model
  (c) remaining-sensors model: the classifier trained for exactly the healthy sensors (our route)
  speed-only: the speed classifier alone, to check whether lab speed settings leak the class

Run `python -m sensefusion.evaluate` after `python -m sensefusion.models`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from sensefusion import config, dataset, features, models

TUNING_REPORT = config.RESULTS_DIR / "tuning_metrics.json"
_UNLOCKED_SPLITS = {"train", "tuning", "calibration"}


def check_split_allowed(split: str) -> None:
    if split not in _UNLOCKED_SPLITS:
        raise PermissionError(
            f"split {split!r} is locked until the design is frozen (Phase 6); "
            "evaluate on 'tuning' instead"
        )


def fill_missing(
    frame: pd.DataFrame,
    missing: Sequence[str],
    how: Literal["zero", "mean"],
    train_means: pd.Series | None = None,
) -> pd.DataFrame:
    """Copy of `frame` with the missing modalities' features overwritten (baselines a and b)."""
    out = frame.copy()
    cols = features.feature_names(tuple(missing))
    if how == "zero":
        out[cols] = 0.0
    elif how == "mean":
        if train_means is None:
            raise ValueError("mean fill needs train_means computed on the train split")
        for c in cols:
            out[c] = float(train_means[c])
    else:
        raise ValueError(f"unknown fill {how!r}")
    return out


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "windows": len(y_true),
    }


def evaluate_split(table: pd.DataFrame, bank: dict, split: str = "tuning") -> dict[str, object]:
    """Per-combination scores and gap-filling baselines on one unlocked split."""
    check_split_allowed(split)
    rows = table[table["split"] == split]
    train = table[table["split"] == "train"]
    y = rows["class"].to_numpy()
    full = tuple(config.MODALITIES)
    means = train[dataset.feature_columns(train)].mean()

    report: dict[str, object] = {
        "split": split,
        "recordings": int(rows["path"].nunique()),
        "windows": len(rows),
        "chance_balanced_accuracy": 1 / len(config.CLASSES),
        "per_combination": {},
        "baselines": {},
    }
    for combo in models.combinations():
        pred = bank[combo].predict_proba_table(rows).idxmax(axis=1).to_numpy()
        entry = scores(y, pred)
        entry["confusion"] = confusion_matrix(y, pred, labels=list(config.CLASSES)).tolist()
        report["per_combination"][models.combo_name(combo)] = entry

    for combo in models.combinations():
        if combo == full:
            continue
        missing = tuple(m for m in full if m not in combo)
        name = models.combo_name(combo)
        result = {"missing": list(missing)}
        for how in ("zero", "mean"):
            filled = fill_missing(rows, missing, how, train_means=means)
            pred = bank[full].predict_proba_table(filled).idxmax(axis=1).to_numpy()
            result[f"{how}_fill"] = scores(y, pred)["balanced_accuracy"]
        result["remaining_sensors_model"] = report["per_combination"][name]["balanced_accuracy"]
        report["baselines"][name] = result
    report["speed_only_balanced_accuracy"] = report["per_combination"]["speed"]["balanced_accuracy"]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="tuning")
    args = parser.parse_args()
    check_split_allowed(args.split)

    table = dataset.load_feature_table()
    bank = models.load_classifiers()
    report = evaluate_split(table, bank, args.split)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    TUNING_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"{args.split}: {report['recordings']} recordings, {report['windows']} windows; "
        f"chance = {report['chance_balanced_accuracy']:.2f}"
    )
    print(f"{'sensors':24s} {'bal.acc':>7s} {'macroF1':>7s}")
    for name, s in report["per_combination"].items():
        print(f"{name:24s} {s['balanced_accuracy']:7.3f} {s['macro_f1']:7.3f}")
    print(f"\n{'available sensors':24s} {'own model':>9s} {'zero-fill':>9s} {'mean-fill':>9s}")
    for name, b in report["baselines"].items():
        print(
            f"{name:24s} {b['remaining_sensors_model']:9.3f} {b['zero_fill']:9.3f} "
            f"{b['mean_fill']:9.3f}"
        )


if __name__ == "__main__":
    main()
