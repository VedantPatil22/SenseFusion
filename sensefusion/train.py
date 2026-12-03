"""Train everything the engine needs: `python -m sensefusion.train [--only STEP ...]`.

Steps:
  classifiers  7 fault classifiers (grouped-CV hyperparameters on train)      ~2.5 min
  health       health-check thresholds from train + tuning windows, all 4 conditions
  reconstruct  9 cross-sensor estimators (fit on train, skill assessed on tuning)

All outputs go to artifacts/models/ and are listed with hashes in its manifest.json.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator

import pandas as pd

from sensefusion import artifacts, config, data, dataset, health, models, reconstruct

HEALTH_FILE = config.ARTIFACTS_DIR / "models" / "health.joblib"
RECONSTRUCT_FILE = config.ARTIFACTS_DIR / "models" / "reconstruct.joblib"
HEALTH_SPLITS = ("train", "tuning")  # guide 3.4: thresholds from train and tuning recordings
STEPS = ("classifiers", "health", "reconstruct")


def _windows(paths: list[str]) -> Iterator:
    for path in paths:
        yield from data.windows(data.load_recording(config.DATA_DIR / path))


def fit_health(splits: pd.DataFrame) -> health.HealthReference:
    paths = sorted(splits.loc[splits["split"].isin(HEALTH_SPLITS), "path"])
    return health.fit_reference(_windows(paths), paths=paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=STEPS, default=list(STEPS))
    steps = parser.parse_args().only
    table = dataset.load_feature_table()

    if "classifiers" in steps:
        bank, report = models.train_all(table)
        models.save_classifiers(bank)
        models.TRAINING_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for combo in models.combinations():
            r = report[models.combo_name(combo)]
            print(
                f"{models.combo_name(combo):24s} cv balanced acc {r['cv_balanced_accuracy']:.3f}  "
                f"features {r['n_features']:2d}  ({r['seconds']} s)"
            )

    if "health" in steps:
        start = time.perf_counter()
        ref = fit_health(data.load_splits())
        artifacts.save_artifact(ref, HEALTH_FILE)
        took = time.perf_counter() - start
        print(
            f"health reference: {ref.n_windows} windows, "
            f"{len(ref.fitted_on)} recordings ({took:.1f} s)"
        )

    if "reconstruct" in steps:
        start = time.perf_counter()
        bank = reconstruct.train_estimators(table)
        artifacts.save_artifact(bank, RECONSTRUCT_FILE)
        print(f"reconstruction: {len(bank)} estimators ({time.perf_counter() - start:.1f} s)")


if __name__ == "__main__":
    main()
