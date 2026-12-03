"""Cross-sensor consistency check (SECURITY_REVIEW S24, S25, S1; approved 3 December 2026).

A sensor can pass its own health checks and still be wrong, for example a noisy microphone, whose
signal already looks like noise. This check compares a sensor's observed features with the estimate
from the *other* healthy sensors. The score is the mean distance in units of each feature's
calibrated range half-width (capped). Above the threshold learned on clean tuning windows, the
sensor is marked Degraded.

Limits, shown to the user: it needs at least two healthy sensors; with exactly two that disagree it
cannot tell which one is wrong, so both are flagged; a sensor that copies the estimate would pass.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping

import numpy as np

from sensefusion import config

CAP = 10.0  # one wildly wrong feature cannot dominate the score


def score(
    observed: Mapping[str, float], estimate: Mapping[str, float], half_width: Mapping[str, float]
) -> float:
    """Mean of min(|observed - estimate| / half-width, CAP) over comparable features (else NaN)."""
    parts = []
    for name, value in observed.items():
        est = estimate.get(name, math.nan)
        hw = half_width.get(name, math.inf)
        if math.isfinite(est) and math.isfinite(hw) and math.isfinite(value) and hw > 0:
            parts.append(min(abs(value - est) / hw, CAP))
    return float(np.mean(parts)) if parts else math.nan


def _others(target: str, ok: Iterable[str]) -> tuple[str, ...]:
    ok = set(ok)
    return tuple(m for m in config.MODALITIES if m in ok and m != target)


def resolve(
    ok: Iterable[str],
    score_fn: Callable[[str, tuple[str, ...]], float],
    threshold_fn: Callable[[str, tuple[str, ...]], float],
) -> dict[str, str]:
    """Which OK sensors to demote, with the reason.

    Each sensor is compared with estimates from **one other sensor at a time**, and its best
    (lowest) ratio score / threshold counts. A bad sensor spoils every estimate made *from* it, so a
    healthy sensor would look inconsistent if checked against all others at once; with single
    sources it always keeps one clean comparison.

    Only informative judges count: `threshold_fn` returns infinity for an estimator too weak to
    judge (for example vibration from speed, which carries no fault information; a severe fault
    would otherwise look like a bad sensor). Such a judge neither flags nor vouches.

    Single-fault assumption: at most one sensor is demoted per window. With three healthy sensors
    the worst offender is demoted. With exactly two that disagree there is no third opinion, so
    both are flagged. Limit: two simultaneous faults that both pass the health checks are not both
    caught.
    """
    remaining = set(ok)
    if len(remaining) < 2:
        return {}
    ratios = {}
    for m in remaining:
        best = math.inf
        for src in _others(m, remaining):
            s, t = score_fn(m, (src,)), threshold_fn(m, (src,))
            if math.isfinite(s) and math.isfinite(t) and t > 0:  # infinite: judge not informative
                best = min(best, s / t)
        if math.isfinite(best) and best > 1.0:
            ratios[m] = best
    if not ratios:
        return {}
    if len(remaining) == 2 and len(ratios) == 2:
        reason = "inconsistent with the other sensor (cannot tell which is wrong)"
        return dict.fromkeys(remaining, reason)
    return {max(ratios, key=ratios.get): "inconsistent with other sensors"}
