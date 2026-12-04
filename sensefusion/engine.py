"""The engine: one window in, one assessment out (architecture: Pipeline).

    window (after any injected failure)
      -> health checks per sensor                         (health)
      -> consistency check among healthy sensors          (consistency)
      -> recovery check for returning sensors             (recovery)
      -> fault classifier for exactly the usable sensors  (models, OBSERVED features only)
      -> conformal fault set -> decision + next action    (uncertainty, decision)
      -> estimates of unusable sensors with ranges        (reconstruct, INFERRED, display only)

`step` takes only the after-failure window. The true label and the hidden original signal are never
passed in, so they cannot reach inference (guide 3.3; tested).
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from sensefusion import (
    artifacts,
    config,
    consistency,
    decision,
    features,
    health,
    models,
    recovery,
    train,
    uncertainty,
)
from sensefusion.types import (
    Decision,
    HealthReport,
    InferredFeatures,
    ObservedFeatures,
    SensorStatus,
)

USABLE_SKILL = 0.5  # median tuning skill needed for "Estimate usable" (with trust >= 0.5)
_NON_NEGATIVE = (
    "rms",
    "p2p",
    "kurtosis",
    "crest",
    "dominant_hz",
    "zcr_hz",
    "centroid_hz",
    "rotation_hz",
)


def is_non_negative(feature: str) -> bool:
    """Features that can never be below zero (levels, frequencies, ratios); log band shares can."""
    return feature.rsplit(".", 1)[-1] in _NON_NEGATIVE


@dataclass
class StepResult:
    health: dict[str, HealthReport]
    status: dict[str, str]  # "OK" | "Degraded" | "Missing" | "Recovering n/3"
    reasons: dict[str, list[str]]
    observed: dict[str, ObservedFeatures]
    inferred: dict[str, InferredFeatures]
    usable: tuple[str, ...]
    active_model: str | None
    probabilities: dict[str, float] | None
    decision: Decision
    recovery: dict[str, int] = field(default_factory=dict)
    timing_ms: float = 0.0


def _ordered(names) -> tuple[str, ...]:
    names = set(names)
    return tuple(m for m in config.MODALITIES if m in names)


class Engine:
    def __init__(self, classifiers, estimators, health_reference, calibration):
        self.classifiers = classifiers
        self.estimators = estimators
        # One CPU core per prediction: single-row calls gain nothing from threads, and n_jobs=-1
        # would let a few sessions saturate a shared server (SECURITY_REVIEW S22).
        for obj in (*classifiers.values(), *estimators.values()):
            obj._model.set_params(n_jobs=1)
        self.calibration: uncertainty.Calibration = calibration
        self._health_reference = health_reference
        n_cal = min(e.n for e in calibration.feature_errors.values())
        self.tracker = recovery.RecoveryTracker(n_calibration=n_cal)
        self.reset()

    @classmethod
    def load(cls) -> Engine:
        files = (
            models.CLASSIFIERS_FILE,
            train.RECONSTRUCT_FILE,
            train.HEALTH_FILE,
            train.CALIBRATION_FILE,
        )
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(
                f"missing artifacts {missing}; run: python -m sensefusion.train"
            )
        return cls(*(artifacts.load_artifact(f) for f in files))

    def reset(self) -> None:
        """Fresh session: clears repeat memory, history, recovery progress, trust and ranges."""
        self.monitor = health.HealthMonitor(self._health_reference)
        self.tracker.reset()
        self._was_usable = dict.fromkeys(config.MODALITIES, True)
        self._history: dict[str, tuple[ObservedFeatures, int]] = {}
        self._step = 0

    def new_recording(self) -> None:
        """The replay moved to another recording: clear repeat memory and history (guide 3.6)."""
        self.monitor.reset_fingerprints()
        self._history.clear()

    def loop_restart(self) -> None:
        """The replay looped back to the start of the same recording. The machine is the same, so
        history stays; only the repeat memory is cleared, because the loop repeats windows."""
        self.monitor.reset_fingerprints()

    # --- helpers ------------------------------------------------------------------------------

    def _estimate(self, target: str, sources: tuple[str, ...], observed) -> InferredFeatures:
        est = self.estimators[(target, sources)]
        return est.estimate({s: observed[s] for s in sources})

    def _half_widths(self, key) -> dict[str, float]:
        errs = self.calibration.feature_errors[key]
        alphas = self.tracker.alphas(key, list(errs.errors))
        return self.calibration.half_widths(key, alphas)

    def _informative(self, key) -> bool:
        """Can this estimator judge its target? Median tuning skill of its known features."""
        est = self.estimators[key]
        known = [s for f, s in (est.skill or {}).items() if f not in est.unknown_features]
        return bool(known) and float(np.median(known)) >= USABLE_SKILL

    def _consistency_threshold(self, key) -> float:
        if not self._informative(key):
            return math.inf
        return self.calibration.consistency_thresholds[key]

    def _consistency_score(self, target, sources, observed) -> float:
        estimate = self._estimate(target, sources, observed)
        return consistency.score(
            observed[target].values, estimate.values, self._half_widths((target, sources))
        )

    def _build_estimate(self, m: str, usable: tuple[str, ...], observed) -> InferredFeatures | None:
        """Estimate of an unusable sensor, choosing per feature between the other sensors and the
        sensor's own last healthy reading, by their tuning-set error at this gap age (guide 3.6).
        Returns None when there is neither a usable source nor recent enough history."""
        cal = self.calibration
        names = features.feature_names((m,))
        key = (m, usable)
        cross, half_cross = None, {}
        if usable:
            cross = self._estimate(m, usable, observed)
            half_cross = self._half_widths(key)
        hist, age = None, None
        if m in self._history:
            age = self._step - self._history[m][1]
            if 1 <= age <= uncertainty.MAX_HISTORY_AGE:
                hist = self._history[m][0]
        if cross is None and hist is None:
            return None

        values, lower, upper, which, skills = {}, {}, {}, {}, []
        for f in names:
            options = []  # (source, value, half-width, tuning error, skill)
            avg = cal.average_tuning_mae[m][f]
            if cross is not None and f not in cross.unknown_features:
                v, hw = cross.values[f], half_cross.get(f, math.inf)
                if math.isfinite(v) and math.isfinite(hw):
                    mae = cal.cross_tuning_mae[key][f]
                    options.append(("cross-sensor", v, hw, mae, 1 - mae / max(avg, 1e-12)))
            if hist is not None:
                v = hist.values[f]
                hw = cal.history_errors[(m, age)].half_width(f, cal.level)
                mae = cal.history_tuning_mae[(m, age)][f]
                if math.isfinite(v) and math.isfinite(hw) and mae < avg:
                    options.append(("history", v, hw, mae, 1 - mae / max(avg, 1e-12)))
            if not options:
                values[f] = math.nan
                continue
            source, v, hw, _, skill = min(options, key=lambda o: o[3])
            values[f] = v
            # Clipping at a physical floor never excludes a true value, so coverage holds.
            lower[f] = max(v - hw, 0.0) if is_non_negative(f) else v - hw
            upper[f] = v + hw
            which[f] = source
            skills.append(skill)

        kinds = set(which.values())
        estimator = kinds.pop() if len(kinds) == 1 else ("mixed" if kinds else "cross-sensor")
        trust, _ = self.tracker.trust(key) if usable else (0.5, 0)
        if not which:
            label = "Unknown"
        elif float(np.median(skills)) >= USABLE_SKILL and trust >= 0.5:
            label = "Estimate usable"
        else:
            label = "Verify manually"
        return InferredFeatures(
            modality=m,
            values=values,
            lower=lower,
            upper=upper,
            estimator=estimator,
            sources=usable,
            history_age_s=age * config.WINDOW_SECONDS if "history" in which.values() else None,
            label=label,
            unknown_features=tuple(f for f in names if f not in which),
            feature_estimator=which,
        )

    # --- the pipeline -------------------------------------------------------------------------

    def step(self, window: Mapping[str, np.ndarray | None]) -> StepResult:
        start = time.perf_counter()
        self._step += 1
        reports: dict[str, HealthReport] = {}
        healthy: dict[str, ObservedFeatures] = {}
        reasons: dict[str, list[str]] = {}
        for m in config.MODALITIES:
            report, observed = self.monitor.check(m, window.get(m))
            reports[m] = report
            reasons[m] = [name for name, ok in report.checks.items() if not ok]
            if observed is not None:
                healthy[m] = observed

        recovering = {m for m in healthy if self.tracker.is_recovering(m)}
        settled = {m: healthy[m] for m in healthy if m not in recovering}
        cal = self.calibration
        demoted = consistency.resolve(
            settled,
            lambda t, s: self._consistency_score(t, s, settled),
            lambda t, s: self._consistency_threshold((t, s)),
        )
        for m, why in demoted.items():
            reasons[m].append(why)
        usable = _ordered(m for m in settled if m not in demoted)

        progress: dict[str, int] = {}
        for m in config.MODALITIES:
            if not self.tracker.is_recovering(m):
                continue
            sources = usable
            if m not in healthy:
                progress[m] = self.tracker.observe(m, False, (m, sources), [])
                continue
            comparisons, clean = [], True
            if sources:
                key = (m, sources)
                est = self._estimate(m, sources, healthy)
                half = self._half_widths(key)
                for f, v in healthy[m].values.items():
                    e, hw = est.values.get(f, math.nan), half.get(f, math.inf)
                    if math.isfinite(e) and math.isfinite(hw):
                        comparisons.append(
                            recovery.Comparison(f, abs(v - e) <= hw, abs(v - e), e, v)
                        )
                s = consistency.score(healthy[m].values, est.values, half)
                clean = not (math.isfinite(s) and s > self._consistency_threshold(key))
                if not clean:
                    reasons[m].append("still inconsistent with other sensors")
            progress[m] = self.tracker.observe(m, clean, (m, sources), comparisons if clean else [])
            if progress[m] == recovery.REQUIRED_CLEAN:
                usable = _ordered((*usable, m))

        for m in config.MODALITIES:
            if m in usable:
                self._was_usable[m] = True
            elif self._was_usable[m] and not self.tracker.is_recovering(m):
                self.tracker.sensor_lost(m)
                self._was_usable[m] = False

        observed = {m: healthy[m] for m in usable}
        probabilities, candidates, active = None, (), None
        if usable:
            clf = self.classifiers[usable]
            probabilities = clf.predict_proba_observed(observed)
            candidates = uncertainty.fault_set(probabilities, cal.class_thresholds[usable])
            active = models.combo_name(usable)

        missing = tuple(m for m in config.MODALITIES if m not in usable)
        suggestion = None
        if usable and len(candidates) != 1:
            suggestion, _ = decision.suggest_sensor(usable, candidates, missing, cal.separation)

        statuses, display = {}, {}
        for m in config.MODALITIES:
            if m in usable:
                statuses[m], display[m] = SensorStatus.OK, "OK"
            elif self.tracker.is_recovering(m) and m in healthy and self.tracker.progress(m) > 0:
                # Only after a clean, consistent returning window. A sensor excluded for
                # disagreeing with the others has not returned: it falls through to Degraded.
                statuses[m] = SensorStatus.DEGRADED
                display[m] = f"Recovering {self.tracker.progress(m)}/{recovery.REQUIRED_CLEAN}"
            elif reports[m].status is SensorStatus.OK:
                statuses[m], display[m] = SensorStatus.DEGRADED, "Degraded"
            else:
                statuses[m], display[m] = reports[m].status, reports[m].status.value
        verdict = decision.decide(statuses, usable, candidates, suggestion)

        inferred = {}
        for m in missing:
            est = self._build_estimate(m, usable, observed)
            if est is not None:
                inferred[m] = est
        for m in usable:  # history is updated after estimating, from evidence-grade data only
            self._history[m] = (observed[m], self._step)

        return StepResult(
            health=reports,
            status=display,
            reasons=reasons,
            observed=observed,
            inferred=inferred,
            usable=usable,
            active_model=active,
            probabilities=probabilities,
            decision=verdict,
            recovery=progress,
            timing_ms=(time.perf_counter() - start) * 1000,
        )
