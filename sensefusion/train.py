"""Train the seven fault classifiers: `python -m sensefusion.train`.

Selects hyperparameters by grouped cross-validation on the train split, fits one random forest per
sensor combination, and writes artifacts/models/classifiers.joblib plus a JSON training report.
"""

from __future__ import annotations

import argparse
import json

from sensefusion import dataset, models


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    table = dataset.load_feature_table()
    bank, report = models.train_all(table)
    models.save_classifiers(bank)
    models.TRAINING_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for combo in models.combinations():
        r = report[models.combo_name(combo)]
        print(
            f"{models.combo_name(combo):24s} cv balanced acc {r['cv_balanced_accuracy']:.3f}  "
            f"features {r['n_features']:2d}  {r['params']}  ({r['seconds']} s)"
        )


if __name__ == "__main__":
    main()
