"""Break-the-system test: random visitor actions, with the safety rules checked after every step.

Rules: only OK sensors are used as evidence; a used sensor is never also inferred; the verdict
matches its candidates; estimates stay inside their ranges (and at or above zero where a reading
cannot be negative); a disconnected sensor is never shown OK; each step takes under a second.
"""

import math

import numpy as np
import pytest

from sensefusion import artifacts, config, engine, models, replay, train
from sensefusion.failures import Failure, FailureKind
from sensefusion.types import is_observed
from sensefusion.ui import recordings_for_demo

KINDS = [
    FailureKind.DISCONNECT,
    FailureKind.NOISE,
    FailureKind.STUCK,
    FailureKind.PACKET_LOSS,
    FailureKind.REPLAY,
]
LEVELS = {FailureKind.PACKET_LOSS: [0.05, 0.2, 0.5, 0.9]}  # the Simulator's slider range
OTHER_LEVELS = [0.1, 0.3, 1.0, 3.0]
STEPS = 150

needs_models = pytest.mark.skipif(
    not (models.CLASSIFIERS_FILE.exists() and train.CALIBRATION_FILE.exists()),
    reason="models not trained (run: python -m sensefusion.train)",
)


def rule_breaks(r, failures) -> list[str]:
    found = []
    ok = {m for m, s in r.status.items() if s == "OK"}
    if not set(r.usable) <= ok:
        found.append(f"used a sensor that is not OK: {r.usable}")
    if set(r.observed) != set(r.usable) or not all(is_observed(o) for o in r.observed.values()):
        found.append("observed evidence does not match the used sensors")
    if set(r.inferred) & set(r.usable):
        found.append("a used sensor is also inferred")
    if (r.probabilities is None) != (not r.usable):
        found.append("model scores without evidence, or evidence without scores")
    if r.probabilities and abs(sum(r.probabilities.values()) - 1) > 1e-6:
        found.append("model scores do not sum to 1")
    if r.active_model != (models.combo_name(r.usable) if r.usable else None):
        found.append(f"model {r.active_model} does not match sensors {r.usable}")
    d = r.decision
    if not set(d.candidates) <= set(config.CLASSES):
        found.append(f"unknown candidate {d.candidates}")
    if not r.usable and not d.outcome.startswith("Cannot"):
        found.append(f"no evidence but verdict {d.outcome}")
    if (len(d.candidates) == 1 and bool(r.usable)) != d.outcome.startswith("Likely"):
        found.append(f"{len(d.candidates)} candidates but verdict {d.outcome}")
    if d.outcome.startswith("Likely") and ("verify manually" in d.outcome) == (ok == set(r.status)):
        found.append(f"'verify manually' does not match sensor health: {d.outcome}")
    for m, est in r.inferred.items():
        for f, v in est.values.items():
            lo, hi = est.lower.get(f), est.upper.get(f)
            if lo is None or hi is None or not math.isfinite(v):
                continue
            if not lo <= v <= hi:
                found.append(f"{m}.{f} estimate outside its range")
            if engine.is_non_negative(f) and lo < 0:
                found.append(f"{m}.{f} range below zero")
    for m, failure in failures.items():
        if failure.kind is FailureKind.DISCONNECT and r.status[m] == "OK":
            found.append(f"{m} disconnected but shown OK")
    if r.timing_ms > 1000:
        found.append(f"step took {r.timing_ms:.0f} ms")
    return found


@needs_models
@pytest.mark.usefixtures("require_data")
def test_random_visitor_actions_never_break_the_safety_rules():
    rng = np.random.default_rng(11)
    files = (
        models.CLASSIFIERS_FILE,
        train.RECONSTRUCT_FILE,
        train.HEALTH_FILE,
        train.CALIBRATION_FILE,
    )
    session = replay.ReplaySession(
        engine.Engine(*(artifacts.load_artifact(f) for f in files)), recordings_for_demo()
    )
    session.advance()
    sensors = list(config.MODALITIES)
    problems = []
    for step in range(STEPS):
        roll = rng.random()
        if roll < 0.2:
            m, kind = sensors[rng.integers(3)], KINDS[rng.integers(len(KINDS))]
            level = float(rng.choice(LEVELS.get(kind, OTHER_LEVELS)))
            session.set_failure(m, Failure(kind, level))
            action = f"break {m} {kind.value} {level}"
        elif roll < 0.32:
            m = sensors[rng.integers(3)]
            session.restore(m)
            action = f"restore {m}"
        elif roll < 0.38:
            session.mystery_failure()
            action = "mystery"
        elif roll < 0.42:
            session.restore_all()
            action = "restore all"
        elif roll < 0.46:
            session.select(int(rng.integers(len(session.recordings))))
            action = "change recording"
        elif roll < 0.49:
            session.reset()
            action = "reset"
        else:
            action = "step"
        r = session.advance()
        problems += [f"step {step} after {action}: {p}" for p in rule_breaks(r, session.failures)]
    assert not problems, "\n".join(problems[:5])
