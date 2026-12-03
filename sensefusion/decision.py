"""Decision rules (guide 3.8) and the suggested sensor to restore.

| Situation                              | Output                              |
|----------------------------------------|-------------------------------------|
| No usable sensor                       | Cannot determine                    |
| Unfamiliar input                       | Cannot determine                    |
| Fault set has 0 or 2+ classes          | Cannot determine, show candidates   |
| One class, but a sensor is not OK      | Likely X, verify manually           |
| One class, all sensors OK              | Likely X                            |
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from sensefusion import config, models
from sensefusion.types import Decision, SensorStatus

CANNOT = "Cannot determine"


def _evidence(usable: Sequence[str], total: int) -> str:
    n = len(usable)
    if n == 0:
        return f"none (0 of {total} sensors usable)"
    level = "strong" if n == total else "partial"
    return f"{level} ({n} of {total} sensors: {', '.join(usable)})"


def decide(
    statuses: Mapping[str, SensorStatus],
    usable: Sequence[str],
    candidates: Sequence[str],
    suggestion: str | None,
    unfamiliar: bool = False,
) -> Decision:
    usable = tuple(usable)
    candidates = tuple(candidates)
    evidence = _evidence(usable, len(statuses))
    if not usable:
        return Decision(CANNOT, (), evidence, "Restore sensors; inspect manually")
    if unfamiliar:
        return Decision(
            CANNOT,
            candidates,
            evidence,
            "Inspect manually; this input is unlike the data the system was built on",
        )
    if len(candidates) != 1:
        if suggestion:
            action = f"Inspect; restore the {suggestion} sensor, it best separates these candidates"
        else:
            action = "Inspect manually; no other sensor is expected to separate these candidates"
        return Decision(CANNOT, candidates, evidence, action, suggestion)
    cls = candidates[0]
    not_ok = [m for m, s in statuses.items() if s is not SensorStatus.OK]
    if not_ok:
        return Decision(
            f"Likely {cls}, verify manually",
            candidates,
            evidence,
            f"Inspect the machine; repair the {', '.join(not_ok)} sensor",
        )
    return Decision(f"Likely {cls}", candidates, evidence, "Follow normal inspection procedure")


def _singles_out(
    records: Sequence[tuple[str, tuple[str, ...]]], candidates: Sequence[str]
) -> float:
    relevant = [(c, fs) for c, fs in records if c in candidates]
    if not relevant:
        return 0.0
    return sum(fs == (c,) for c, fs in relevant) / len(relevant)


def suggest_sensor(
    usable: Sequence[str],
    candidates: Sequence[str],
    missing: Sequence[str],
    separation: Mapping[str, Sequence[tuple[str, tuple[str, ...]]]],
) -> tuple[str | None, float]:
    """The missing sensor that, on tuning data, most often narrows these candidates to the true
    class. Returns (None, current share) if no missing sensor does better than the current set."""
    current = models.combo_name(tuple(m for m in config.MODALITIES if m in usable))
    base = _singles_out(separation.get(current, []), candidates)
    best, best_share = None, base
    for m in missing:
        combo = tuple(x for x in config.MODALITIES if x in usable or x == m)
        name = models.combo_name(combo)
        if name not in separation:
            continue
        share = _singles_out(separation[name], candidates)
        if share > best_share:
            best, best_share = m, share
    return best, best_share
