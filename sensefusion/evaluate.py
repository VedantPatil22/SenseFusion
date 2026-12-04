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
    freeze,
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
    """The test split is usable only inside `freeze.test_unlocked` (after the design freeze)."""
    if split == "test" and freeze.is_unlocked():
        return
    if split not in _UNLOCKED_SPLITS:
        raise PermissionError(
            f"split {split!r} is locked: freeze the design and run `--final` to use it"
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


BLIND_SPOT_REPORT = config.RESULTS_DIR / "blind_spot_map.json"
HISTORY_REPORT = config.RESULTS_DIR / "history_metrics.json"


def history_report(calib) -> dict:
    """Tuning error of the history estimate by gap age vs the best other-sensor estimate, each as
    a median over features of MAE / training-average MAE (1.0 = no better than the average)."""
    out = {"split": "tuning", "targets": {}}
    for m in config.MODALITIES:
        avg = calib.average_tuning_mae[m]
        ratios = {
            "+".join(k[1]): float(np.median([calib.cross_tuning_mae[k][f] / avg[f] for f in avg]))
            for k in calib.cross_tuning_mae
            if k[0] == m
        }
        best = min(ratios, key=ratios.get)
        out["targets"][m] = {
            "best_other_sensors": best,
            "other_sensors_ratio": round(ratios[best], 3),
            "history_ratio_by_age": {
                str(a): round(
                    float(np.median([calib.history_tuning_mae[(m, a)][f] / avg[f] for f in avg])), 3
                )
                for a in range(1, uncertainty.MAX_HISTORY_AGE + 1)
            },
        }
    return out


def blind_spot_map(table, classifiers, calib, split: str = "tuning") -> dict:
    """Per condition and sensor combination: share of windows singled out correctly, confidently
    wrong (a one-class answer that is wrong) and refused (Cannot determine). Guide 3.10.

    Development version on tuning; the final map is computed on test after the design freeze.
    """
    check_split_allowed(split)
    rows = table[table["split"] == split]
    out = {"split": split, "level": calib.level, "cells": {}}
    for combo, clf in classifiers.items():
        proba = clf.predict_proba_table(rows)
        sets = pd.Series(
            [
                uncertainty.fault_set(proba.loc[i].to_dict(), calib.class_thresholds[combo])
                for i in rows.index
            ],
            index=rows.index,
        )
        by_class = {}
        for cls in config.CLASSES:
            mask = rows["class"] == cls
            s = sets[mask]
            single = s.map(len) == 1
            right = s.map(lambda fs, c=cls: fs == (c,))
            by_class[cls] = {
                "singled_out": round(float(right.mean()), 4),
                "confident_wrong": round(float((single & ~right).mean()), 4),
                "refused": round(float((~single).mean()), 4),
                "recordings": int(rows.loc[mask, "path"].nunique()),
                "windows": int(mask.sum()),
            }
        out["cells"][models.combo_name(combo)] = by_class
    return out


def blind_spot_takeaways(bsm: dict) -> list[str]:
    """Plain-language findings computed from the map (never written by hand)."""
    cells = bsm["cells"]

    def name(cls: str) -> str:
        return cls.replace("-", " ")

    notes = []
    for combo, by_class in cells.items():
        refused = np.mean([c["refused"] for c in by_class.values()])
        if refused >= 0.95:
            notes.append(
                f"With {combo} alone the system refuses {refused:.0%} of the time: these sensors "
                "cannot single out any condition, so it says so instead of guessing."
            )
    mean_right = {
        combo: np.mean([c["singled_out"] for c in bc.values()]) for combo, bc in cells.items()
    }
    top = max(mean_right.values())
    best = [c for c, v in mean_right.items() if abs(v - top) < 1e-9]
    if len(best) > 1:
        notes.append(
            f"Best sensor sets (tied): {', '.join(best)}. Each singles out the correct "
            f"condition in {top:.0%} of seconds on average."
        )
    else:
        notes.append(
            f"Best sensor set: {best[0]}, which singles out the correct condition in "
            f"{top:.0%} of seconds on average."
        )
    combo, cls, cell = max(
        ((co, cl, ce) for co, bc in cells.items() for cl, ce in bc.items()),
        key=lambda x: x[2]["confident_wrong"],
    )
    if cell["confident_wrong"] > 0:
        notes.append(
            f"Riskiest cell: {name(cls)} with {combo}, confidently wrong in "
            f"{cell['confident_wrong']:.0%} of seconds."
        )
    return notes


def consistency_report(eng, splits: pd.DataFrame, calib, split: str = "calibration") -> dict:
    """Engine-level check: false alarms on clean data, and how often a noisy microphone is
    excluded (SECURITY_REVIEW S24). On calibration, the windows used to build the ranges are
    skipped; on test, every window counts."""
    check_split_allowed(split)
    rng = np.random.default_rng(config.RANDOM_SEED)
    paths = sorted(splits.loc[splits["split"] == split, "path"])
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
            if split == "calibration" and w == calib.window_choice.get(path):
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
        "split": split if split != "calibration" else "calibration (windows not used for ranges)",
        "recordings": len(paths),
        "rates": rates,
    }


METRICS_FILE = config.RESULTS_DIR / "metrics.json"


def recording_level(table, classifiers, split: str) -> dict:
    """Accuracy per recording (majority vote over its windows), next to window counts (S21)."""
    check_split_allowed(split)
    rows = table[table["split"] == split]
    out = {}
    for combo, clf in classifiers.items():
        pred = clf.predict_proba_table(rows).idxmax(axis=1)
        votes = pd.DataFrame({"path": rows["path"], "true": rows["class"], "pred": pred})
        per_rec = votes.groupby("path").agg(
            true=("true", "first"), pred=("pred", lambda s: s.value_counts().idxmax())
        )
        out[models.combo_name(combo)] = {
            "accuracy": round(float((per_rec["true"] == per_rec["pred"]).mean()), 4),
            "recordings": len(per_rec),
            "wrong_recordings": sorted(per_rec.index[per_rec["true"] != per_rec["pred"]]),
        }
    return out


def history_on_split(table, estimators, split: str) -> dict:
    """Last-reading estimate vs the best other-sensor estimate, measured on one split."""
    check_split_allowed(split)
    rows = table[table["split"] == split]
    train = table[table["split"] == "train"]
    out = {"split": split, "targets": {}}
    for m in config.MODALITIES:
        names = features.feature_names((m,))
        truth = rows[names].to_numpy(dtype=float)
        avg = np.abs(truth - train[names].mean().to_numpy()).mean(axis=0)
        ratios = {}
        for (target, sources), est in estimators.items():
            if target == m:
                err = np.abs(est.predict_table(rows).to_numpy() - truth).mean(axis=0)
                ratios["+".join(sources)] = float(np.median(err / np.maximum(avg, 1e-12)))
        best = min(ratios, key=ratios.get)
        by_age = {}
        for age in range(1, uncertainty.MAX_HISTORY_AGE + 1):
            diffs = [
                np.abs(g[age:] - g[:-age])
                for _, grp in rows.groupby("path")
                if len(g := grp.sort_values("window")[names].to_numpy(dtype=float)) > age
            ]
            mae = np.concatenate(diffs).mean(axis=0)
            by_age[str(age)] = round(float(np.median(mae / np.maximum(avg, 1e-12))), 3)
        out["targets"][m] = {
            "best_other_sensors": best,
            "other_sensors_ratio": round(ratios[best], 3),
            "history_ratio_by_age": by_age,
        }
    return out


def timing(eng, splits: pd.DataFrame, split: str) -> dict:
    """Processing time per window through the whole engine, all sensors and vibration lost."""
    check_split_allowed(split)
    paths = sorted(splits.loc[splits["split"] == split, "path"])
    times = {"all_sensors": [], "vibration_lost": []}
    for path in paths:
        wins = data.windows(data.load_recording(config.DATA_DIR / path))
        for case in times:
            eng.reset()
            for window in wins:
                signals = {
                    m: window[:, [config.COLUMNS.index(c) for c in cols]].copy()
                    for m, cols in config.MODALITIES.items()
                }
                if case == "vibration_lost":
                    signals["vibration"] = None
                times[case].append(eng.step(signals).timing_ms)
    return {
        case: {
            "mean_ms": round(float(np.mean(v)), 1),
            "p95_ms": round(float(np.percentile(v, 95)), 1),
            "windows": len(v),
        }
        for case, v in times.items()
    }


def final_evaluation(reason: str) -> dict:
    """The one-time evaluation on the locked test split, after the design freeze."""
    from datetime import UTC, datetime

    from sensefusion import engine

    with freeze.test_unlocked(reason):
        table = dataset.load_feature_table()
        splits = data.load_splits()
        classifiers = models.load_classifiers()
        estimators = artifacts.load_artifact(train.RECONSTRUCT_FILE)
        calib = artifacts.load_artifact(train.CALIBRATION_FILE)
        reference = artifacts.load_artifact(train.HEALTH_FILE)
        eng = engine.Engine(classifiers, estimators, reference, calib)
        rows = table[table["split"] == "test"]
        metrics = {
            "provenance": {
                "freeze": freeze.read_freeze(),
                "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "git_commit_at_evaluation": freeze.git_commit(),
            },
            "split": "test",
            "recordings": int(rows["path"].nunique()),
            "windows": len(rows),
            "classification": evaluate_split(table, classifiers, "test"),
            "recording_level": recording_level(table, classifiers, "test"),
            "uncertainty": uncertainty_report(table, classifiers, estimators, calib, "test"),
            "blind_spot": blind_spot_map(table, classifiers, calib, "test"),
            "health": health_detection(reference, splits, "test"),
            "consistency": consistency_report(eng, splits, calib, "test"),
            "reconstruction": reconstruction_report(estimators, table, "test"),
            "history": history_on_split(table, estimators, "test"),
            "timing": timing(eng, splits, "test"),
        }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="tuning")
    parser.add_argument(
        "--what",
        nargs="+",
        choices=(
            "classify",
            "health",
            "reconstruct",
            "uncertainty",
            "consistency",
            "blindspot",
            "history",
        ),
        default=[
            "classify",
            "health",
            "reconstruct",
            "uncertainty",
            "consistency",
            "blindspot",
            "history",
        ],
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="record the design freeze (hashes of decision code, split and models), then stop",
    )
    parser.add_argument(
        "--final",
        metavar="REASON",
        help="run the one-time test-set evaluation (needs a matching freeze); writes metrics.json",
    )
    args = parser.parse_args()
    config.RESULTS_DIR.mkdir(exist_ok=True)
    if args.freeze:
        record = freeze.write_freeze()
        print(f"design frozen at commit {record['git_commit']}: {freeze.FREEZE_FILE.name}")
        return
    if args.final:
        m = final_evaluation(args.final)
        c = m["classification"]["per_combination"]
        print(f"test set: {m['recordings']} recordings, {m['windows']} windows")
        for name, s in c.items():
            print(f"  {name:24s} balanced accuracy {s['balanced_accuracy']:.3f}")
        print(f"wrote {METRICS_FILE.name}")
        return
    check_split_allowed(args.split)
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

    if "history" in args.what:
        rep = history_report(artifacts.load_artifact(train.CALIBRATION_FILE))
        HISTORY_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print("\nhistory vs other sensors (tuning; error / training-average error):")
        for m, r in rep["targets"].items():
            print(
                f"{m:10s} other sensors ({r['best_other_sensors']}) {r['other_sensors_ratio']:.2f}"
                f"; history by age {r['history_ratio_by_age']}"
            )

    if "blindspot" in args.what:
        rep = blind_spot_map(
            table, models.load_classifiers(), artifacts.load_artifact(train.CALIBRATION_FILE)
        )
        BLIND_SPOT_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nblind spot map on {rep['split']}: share singled out correctly")
        for combo, by_class in rep["cells"].items():
            print(
                f"{combo:24s} "
                + " ".join(f"{c[:5]} {v['singled_out']:.2f}" for c, v in by_class.items())
            )
        for note in blind_spot_takeaways(rep):
            print(f"- {note}")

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
