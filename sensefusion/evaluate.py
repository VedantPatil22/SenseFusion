"""Evaluation and baselines.

Phase 2 scope: tuning split only. The test split stays locked until the design is frozen
(guide 5: "freeze all choices before running the test set"); `check_split_allowed` enforces it.

Baselines (guide 5):
  (a) zero-fill: missing sensor's features set to 0, then the 3-sensor model
  (b) mean-fill: missing sensor's features set to the training mean, then the 3-sensor model
  (c) remaining-sensors model: the classifier trained for exactly the healthy sensors (our route)
  speed-only: the speed classifier alone, to check whether lab speed settings leak the class

Phase 3 adds sensor-failure detection rates and reconstruction error, both on the calibration
split, which the health thresholds and the Unknown-feature choice never saw.

Phase 4 adds fault-set and feature-range coverage (tuning) and the consistency check (calibration
windows not used to build the ranges).

Run after `python -m sensefusion.train`:
    python -m sensefusion.evaluate [--what classify health reconstruct uncertainty consistency]
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from sensefusion import (
    artifacts,
    config,
    data,
    dataset,
    features,
    health,
    models,
    train,
    uncertainty,
)
from sensefusion.failures import Failure, FailureKind, inject
from sensefusion.types import SensorStatus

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


HEALTH_REPORT = config.RESULTS_DIR / "health_metrics.json"
RECONSTRUCTION_REPORT = config.RESULTS_DIR / "reconstruction_metrics.json"

# Failure scenarios for detection rates (guide 3.4: per failure type, including mild noise).
SCENARIOS: dict[str, Failure | None] = {
    "clean": None,
    "disconnect": Failure(FailureKind.DISCONNECT),
    "noise_mild_0.3": Failure(FailureKind.NOISE, 0.3),
    "noise_medium_1.0": Failure(FailureKind.NOISE, 1.0),
    "noise_strong_3.0": Failure(FailureKind.NOISE, 3.0),
    "stuck": Failure(FailureKind.STUCK),
    "packet_loss_5pct": Failure(FailureKind.PACKET_LOSS, 0.05),
    "packet_loss_20pct": Failure(FailureKind.PACKET_LOSS, 0.20),
    "replay": Failure(FailureKind.REPLAY),
}


def health_detection(
    reference: health.HealthReference, splits: pd.DataFrame, split: str = "calibration"
) -> dict[str, object]:
    """Share of windows flagged not-OK per modality and scenario; 'clean' is the false-alarm rate.

    Uses recordings the thresholds never saw (calibration by default). Replay injects the previous
    clean window of the same recording.
    """
    check_split_allowed(split)
    rng = np.random.default_rng(config.RANDOM_SEED)
    paths = sorted(splits.loc[splits["split"] == split, "path"])
    flagged = {m: {s: [] for s in SCENARIOS} for m in config.MODALITIES}
    reasons = {m: {} for m in config.MODALITIES}
    for path in paths:
        monitor = health.HealthMonitor(reference)
        previous: dict[str, np.ndarray] = {}
        for window in data.windows(data.load_recording(config.DATA_DIR / path)):
            for m, columns in config.MODALITIES.items():
                sig = window[:, [config.COLUMNS.index(c) for c in columns]]
                for name, failure in SCENARIOS.items():
                    if failure is None:
                        report, _ = monitor.check(m, sig.copy())
                        for check, ok in report.checks.items():
                            if not ok:
                                reasons[m][check] = reasons[m].get(check, 0) + 1
                    elif failure.kind is FailureKind.REPLAY:
                        if m not in previous:
                            continue
                        report, _ = monitor.check(m, inject(sig, failure, rng, previous[m]))
                    else:
                        report, _ = monitor.check(m, inject(sig, failure, rng))
                    flagged[m][name].append(report.status is not SensorStatus.OK)
                previous[m] = sig.copy()
    rates = {
        m: {s: {"flagged": round(float(np.mean(v)), 4), "windows": len(v)} for s, v in d.items()}
        for m, d in flagged.items()
    }
    return {
        "split": split,
        "recordings": len(paths),
        "rates": rates,
        "false_alarm_reasons": reasons,
    }


def reconstruction_report(bank: dict, table: pd.DataFrame, split: str = "calibration") -> dict:
    """Error of each cross-sensor estimator vs the training-average baseline (guide 5, d).

    Errors are normalised by each feature's training standard deviation before averaging, so
    features on different scales can be combined. Uses calibration rows by default, because the
    tuning rows were used to decide which features are Unknown.
    """
    check_split_allowed(split)
    train = table[table["split"] == "train"]
    rows = table[table["split"] == split]
    out = {"split": split, "recordings": int(rows["path"].nunique()), "estimators": {}}
    for (target, sources), est in bank.items():
        cols = est.output_names
        std = train[cols].std().replace(0, np.nan)
        truth = rows[cols]
        err_model = (est.predict_table(rows) - truth).abs().div(std).mean()
        err_mean = (train[cols].mean() - truth).abs().div(std).mean()
        usable = [c for c in cols if c not in est.unknown_features]
        out["estimators"][f"{target}<-{'+'.join(sources)}"] = {
            "normalised_mae_estimator": round(float(err_model[usable].mean()), 4)
            if usable
            else None,
            "normalised_mae_training_average": round(float(err_mean[usable].mean()), 4)
            if usable
            else None,
            "features": len(cols),
            "unknown_features": len(est.unknown_features),
        }
    return out


UNCERTAINTY_REPORT = config.RESULTS_DIR / "uncertainty_metrics.json"
CONSISTENCY_REPORT = config.RESULTS_DIR / "consistency_metrics.json"


def uncertainty_report(table, classifiers, estimators, calib, split: str = "tuning") -> dict:
    """Fault-set and feature-range behaviour on a split the calibration never saw (tuning)."""
    check_split_allowed(split)
    rows = table[table["split"] == split]
    train_rows = table[table["split"] == "train"]
    y = rows["class"].to_numpy()
    out = {
        "split": split,
        "recordings": int(rows["path"].nunique()),
        "windows": len(rows),
        "level": calib.level,
        "fault_sets": {},
        "ranges": {},
    }
    for combo, clf in classifiers.items():
        proba = clf.predict_proba_table(rows)
        sets = [
            uncertainty.fault_set(proba.loc[i].to_dict(), calib.class_thresholds[combo])
            for i in rows.index
        ]
        single = np.array([len(s) == 1 for s in sets])
        hit = np.array([c in s for c, s in zip(y, sets, strict=True)])
        called = np.array([s[0] if len(s) == 1 else "" for s in sets])
        out["fault_sets"][models.combo_name(combo)] = {
            "coverage": round(float(hit.mean()), 4),
            "single_correct": round(float((single & hit).mean()), 4),
            "single_wrong": round(float((single & ~hit).mean()), 4),  # confident-wrong
            "refused": round(float((~single).mean()), 4),
            "mean_set_size": round(float(np.mean([len(s) for s in sets])), 3),
            "missed_faults": int(((y != "normal") & (called == "normal")).sum()),
            "false_alarms": int(((y == "normal") & single & (called != "normal")).sum()),
        }
    for key, est in estimators.items():
        half = calib.half_widths(key)
        known = [
            f for f in est.output_names if f not in est.unknown_features and math.isfinite(half[f])
        ]
        if not known:
            continue
        pred = est.predict_table(rows)[known]
        truth = rows[known]
        hw = pd.Series({f: half[f] for f in known})
        inside = (pred - truth).abs().le(hw, axis=1)
        width = (2 * hw / train_rows[known].std().replace(0, np.nan)).mean()
        out["ranges"][f"{key[0]}<-{'+'.join(key[1])}"] = {
            "coverage": round(float(inside.to_numpy().mean()), 4),
            "worst_feature_coverage": round(float(inside.mean().min()), 4),
            "mean_width_in_train_std": round(float(width), 3),
            "features": len(known),
        }
    return out


def consistency_report(eng, splits: pd.DataFrame, calib) -> dict:
    """Engine-level check on calibration windows **not** used to build the ranges: false alarms on
    clean data, and how often a noisy microphone is now excluded (SECURITY_REVIEW S24)."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    paths = sorted(splits.loc[splits["split"] == "calibration", "path"])
    scenarios = {
        "clean": None,
        "sound_noise_mild_0.3": Failure(FailureKind.NOISE, 0.3),
        "sound_noise_medium_1.0": Failure(FailureKind.NOISE, 1.0),
        "sound_noise_strong_3.0": Failure(FailureKind.NOISE, 3.0),
    }
    tally = {
        s: {
            "windows": 0,
            "sound_excluded": 0,
            "by_consistency": 0,
            "any_demoted": 0,
            "other_sensor_wrongly_demoted": 0,
        }
        for s in scenarios
    }
    for path in paths:
        wins = data.windows(data.load_recording(config.DATA_DIR / path))
        for w, window in enumerate(wins):
            if w == calib.window_choice.get(path):
                continue  # used to build the ranges
            base = {
                m: window[:, [config.COLUMNS.index(c) for c in cols]].copy()
                for m, cols in config.MODALITIES.items()
            }
            for name, failure in scenarios.items():
                signals = dict(base)
                if failure is not None:
                    signals["sound"] = inject(base["sound"], failure, rng)
                eng.reset()
                r = eng.step(signals)
                t = tally[name]
                t["windows"] += 1
                t["sound_excluded"] += "sound" not in r.usable
                t["by_consistency"] += any("inconsistent" in x for x in r.reasons["sound"])
                t["any_demoted"] += any(
                    "inconsistent" in x for m in config.MODALITIES for x in r.reasons[m]
                )
                t["other_sensor_wrongly_demoted"] += any(
                    "inconsistent" in x
                    for m in config.MODALITIES
                    if m != "sound"
                    for x in r.reasons[m]
                )
    rates = {
        s: {k: (round(v / t["windows"], 4) if k != "windows" else v) for k, v in t.items()}
        for s, t in tally.items()
    }
    return {
        "split": "calibration (windows not used for ranges)",
        "recordings": len(paths),
        "rates": rates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="tuning")
    parser.add_argument(
        "--what",
        nargs="+",
        choices=("classify", "health", "reconstruct", "uncertainty", "consistency"),
        default=["classify", "health", "reconstruct", "uncertainty", "consistency"],
    )
    args = parser.parse_args()
    check_split_allowed(args.split)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    table = dataset.load_feature_table()

    if "health" in args.what:
        ref = artifacts.load_artifact(train.HEALTH_FILE)
        rep = health_detection(ref, data.load_splits())
        HEALTH_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nhealth checks on {rep['split']} ({rep['recordings']} recordings): share flagged")
        print(f"{'scenario':20s} " + " ".join(f"{m:>9s}" for m in config.MODALITIES))
        for s in SCENARIOS:
            print(
                f"{s:20s} "
                + " ".join(f"{rep['rates'][m][s]['flagged']:9.3f}" for m in config.MODALITIES)
            )
        print(f"false-alarm reasons: {rep['false_alarm_reasons']}")

    if "reconstruct" in args.what:
        bank = artifacts.load_artifact(train.RECONSTRUCT_FILE)
        rep = reconstruction_report(bank, table)
        RECONSTRUCTION_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nreconstruction on {rep['split']}: normalised MAE (lower is better)")
        print(f"{'estimator':32s} {'model':>7s} {'average':>7s} {'unknown':>9s}")
        for name, r in rep["estimators"].items():
            model = (
                "-"
                if r["normalised_mae_estimator"] is None
                else f"{r['normalised_mae_estimator']:.3f}"
            )
            avg = (
                "-"
                if r["normalised_mae_training_average"] is None
                else (f"{r['normalised_mae_training_average']:.3f}")
            )
            print(f"{name:32s} {model:>7s} {avg:>7s} {r['unknown_features']:>4d}/{r['features']}")

    if "uncertainty" in args.what:
        calib = artifacts.load_artifact(train.CALIBRATION_FILE)
        rep = uncertainty_report(
            table,
            models.load_classifiers(),
            artifacts.load_artifact(train.RECONSTRUCT_FILE),
            calib,
        )
        UNCERTAINTY_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(
            f"\nfault sets on {rep['split']} ({rep['recordings']} recordings, "
            f"{rep['windows']} windows), target level {rep['level']}"
        )
        print(
            f"{'sensors':24s} {'cover':>6s} {'right':>6s} {'wrong':>6s} {'refuse':>6s} "
            f"{'size':>5s} {'missed':>6s} {'f.alarm':>7s}"
        )
        for name, r in rep["fault_sets"].items():
            print(
                f"{name:24s} {r['coverage']:6.3f} {r['single_correct']:6.3f} "
                f"{r['single_wrong']:6.3f} {r['refused']:6.3f} {r['mean_set_size']:5.2f} "
                f"{r['missed_faults']:6d} {r['false_alarms']:7d}"
            )
        print(f"\nfeature ranges on {rep['split']}: share of true values inside the range")
        for name, r in rep["ranges"].items():
            print(
                f"{name:32s} coverage {r['coverage']:.3f} (worst feature "
                f"{r['worst_feature_coverage']:.3f}), width {r['mean_width_in_train_std']:.2f} "
                f"train std, {r['features']} features"
            )

    if "consistency" in args.what:
        from sensefusion import engine

        eng = engine.Engine.load()
        rep = consistency_report(eng, data.load_splits(), eng.calibration)
        CONSISTENCY_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nconsistency check, {rep['split']}, {rep['recordings']} recordings")
        for name, r in rep["rates"].items():
            print(
                f"{name:24s} sound excluded {r['sound_excluded']:.3f} "
                f"(by consistency {r['by_consistency']:.3f}); "
                f"healthy vibration/speed wrongly demoted "
                f"{r['other_sensor_wrongly_demoted']:.3f}  [{r['windows']} windows]"
            )

    if "classify" not in args.what:
        return
    bank = models.load_classifiers()
    report = evaluate_split(table, bank, args.split)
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
