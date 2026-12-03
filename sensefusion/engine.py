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

import dataclasses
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
        """Start a fresh session: clears repeat memory, recovery progress, trust and ranges."""
        self.monitor = health.HealthMonitor(self._health_reference)
        self.tracker.reset()
        self._was_usable = dict.fromkeys(config.MODALITIES, True)

    def new_recording(self) -> None:
        """The replay moved to another recording or looped back to its start."""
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

    def _with_ranges(self, inferred: InferredFeatures, key) -> InferredFeatures:
        half = self._half_widths(key)
        lower, upper = {}, {}
        for f, v in inferred.values.items():
            hw = half.get(f, math.inf)
            if math.isfinite(v) and math.isfinite(hw):
                lower[f], upper[f] = v - hw, v + hw
        est = self.estimators[key]
        known = [s for f, s in (est.skill or {}).items() if f not in est.unknown_features]
        trust, _ = self.tracker.trust(key)
        if not lower:
            label = "Unknown"
        elif known and float(np.median(known)) >= USABLE_SKILL and trust >= 0.5:
            label = "Estimate usable"
        else:
            label = "Verify manually"
        return dataclasses.replace(inferred, lower=lower, upper=upper, label=label)

    # --- the pipeline -------------------------------------------------------------------------

    def step(self, window: Mapping[str, np.ndarray | None]) -> StepResult:
        start = time.perf_counter()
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
                        comparisons.append(recovery.Comparison(f, abs(v - e) <= hw, abs(v - e)))
                s = consistency.score(healthy[m].values, est.values, half)
                clean = not (math.isfinite(s) and s > self._consistency_threshold(key))
                if not clean:
                    reasons[m].append("inconsistent with other sensors while returning")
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
            elif self.tracker.is_recovering(m) and m in healthy:
                statuses[m] = SensorStatus.DEGRADED
                display[m] = f"Recovering {self.tracker.progress(m)}/{recovery.REQUIRED_CLEAN}"
            elif reports[m].status is SensorStatus.OK:
                statuses[m], display[m] = SensorStatus.DEGRADED, "Degraded"
            else:
                statuses[m], display[m] = reports[m].status, reports[m].status.value
        verdict = decision.decide(statuses, usable, candidates, suggestion)

        inferred = {}
        if usable:
            for m in missing:
                inferred[m] = self._with_ranges(self._estimate(m, usable, observed), (m, usable))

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
