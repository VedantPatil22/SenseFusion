"""Recovery and recalibration when a missing sensor returns (guide 3.9).

1. Wait for 3 consecutive clean windows from the returned sensor.
2. Compare each with the estimate from the *other* sensors (never using the returned sensor itself).
3. Record error and inside / outside range per feature.
4. Trust per (target, sources) = (hits + 1) / (total + 2), counting each feature comparison.
5. Range level per feature: alpha_new = alpha + gamma * (0.1 - err), err = 1 if outside else 0,
   kept within what the calibration count supports.
6. Switch back to observed values.

A window that is not clean restarts the count and updates nothing, so a still-faulty sensor cannot
raise trust. This adjusts ranges and trust only; it never retrains the fault classifier.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from sensefusion import uncertainty

REQUIRED_CLEAN = 3
Key = tuple[str, tuple[str, ...]]


@dataclass(frozen=True)
class Comparison:
    feature: str
    inside: bool
    error: float
    estimate: float | None = None
    actual: float | None = None


class RecoveryTracker:
    def __init__(
        self,
        n_calibration: int,
        base_alpha: float = 0.1,
        gamma: float = 0.02,
        target_error_rate: float = 0.1,
    ):
        self.base_alpha = base_alpha
        self.gamma = gamma
        self.target = target_error_rate
        self.bounds = uncertainty.alpha_bounds(n_calibration)
        self.reset()

    def reset(self) -> None:
        self._progress: dict[str, int] = {}
        self._recovering: set[str] = set()
        self._trust: dict[Key, list[int]] = {}
        self._alpha: dict[tuple[Key, str], float] = {}
        self.log: list[dict] = []

    def sensor_lost(self, modality: str) -> None:
        self._recovering.add(modality)
        self._progress[modality] = 0

    def is_recovering(self, modality: str) -> bool:
        return modality in self._recovering

    def progress(self, modality: str) -> int:
        return self._progress.get(modality, 0)

    def trust(self, key: Key) -> tuple[float, int]:
        hits, total = self._trust.get(key, [0, 0])
        return (hits + 1) / (total + 2), total

    def alpha(self, key: Key, feature: str) -> float:
        return self._alpha.get((key, feature), self.base_alpha)

    def trust_table(self) -> list[dict]:
        """Every (target, sources) pair with real comparisons so far."""
        return [
            {
                "target": key[0],
                "sources": key[1],
                "hits": hits,
                "compared": total,
                "trust": (hits + 1) / (total + 2),
            }
            for key, (hits, total) in self._trust.items()
        ]

    def adapted(self) -> list[dict]:
        """Range levels that recovery comparisons have changed from the starting level."""
        return [
            {
                "target": key[0],
                "sources": key[1],
                "feature": feature,
                "alpha_before": self.base_alpha,
                "alpha_now": alpha,
            }
            for (key, feature), alpha in self._alpha.items()
            if abs(alpha - self.base_alpha) > 1e-12
        ]

    def alphas(self, key: Key, features: Sequence[str]) -> dict[str, float]:
        return {f: self.alpha(key, f) for f in features}

    def observe(
        self, modality: str, clean: bool, key: Key, comparisons: Sequence[Comparison]
    ) -> int:
        """Record one window from a returned sensor; returns progress (0 to REQUIRED_CLEAN)."""
        target, sources = key
        if target in sources:
            raise ValueError("a returned sensor must never be used to estimate itself")
        if modality not in self._recovering:
            return 0
        if not clean:
            self._progress[modality] = 0
            self.log.append({"sensor": modality, "event": "returned but not clean; count reset"})
            return 0

        hits = sum(c.inside for c in comparisons)
        counts = self._trust.setdefault(key, [0, 0])
        before = self.trust(key)[0]
        counts[0] += hits
        counts[1] += len(comparisons)
        lo, hi = self.bounds
        for c in comparisons:
            err = 0.0 if c.inside else 1.0
            new = self.alpha(key, c.feature) + self.gamma * (self.target - err)
            self._alpha[(key, c.feature)] = float(np.clip(new, lo, hi))

        self._progress[modality] += 1
        self.log.append(
            {
                "sensor": modality,
                "event": f"clean window {self._progress[modality]}/{REQUIRED_CLEAN}",
                "sources": key[1],
                "inside": hits,
                "compared": len(comparisons),
                "trust_before": round(before, 3),
                "trust_after": round(self.trust(key)[0], 3),
                "comparisons": [
                    {
                        "feature": c.feature,
                        "inside": c.inside,
                        "error": c.error,
                        "estimate": c.estimate,
                        "actual": c.actual,
                    }
                    for c in comparisons
                ],
            }
        )
        if self._progress[modality] >= REQUIRED_CLEAN:
            self._recovering.discard(modality)
            self._progress[modality] = 0
            self.log.append({"sensor": modality, "event": "recovered; switched back to observed"})
            return REQUIRED_CLEAN
        return self._progress[modality]
