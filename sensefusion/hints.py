"""Next-step guide for the Live Monitor: tells a first-time visitor what just happened and where
to look next. Pure logic (no Streamlit), so it is unit-tested."""

from __future__ import annotations

SENSOR_NAME = {"vibration": "Vibration", "sound": "Sound", "speed": "Rotation speed"}
CHECK_TEXT = {
    "connected": "no data received",
    "complete": "samples lost",
    "not_flat": "flat signal (stuck)",
    "level_in_range": "level outside the normal range",
    "noise_in_range": "noise level too high",
    "not_clipped": "signal clipping",
    "typical": "readings unlike normal operation",
    "not_repeated": "repeated data (an old second replayed)",
}
PAGE_ESTIMATE = "views/estimate.py"
PAGE_RECOVERY = "views/recovery.py"
PAGE_BLIND_SPOT = "views/blind_spot.py"


def reason_text(reason: str) -> str:
    return CHECK_TEXT.get(reason, reason)


def next_step(result, mystery_active: bool) -> tuple[str, str | None]:
    """(what to tell the visitor, page to suggest or None)."""
    status = result.status
    recovering = [m for m, s in status.items() if s.startswith("Recovering")]
    flagged = [m for m, s in status.items() if s in ("Missing", "Degraded")]
    if recovering:
        m = recovering[0]
        return (
            f"{SENSOR_NAME[m]} is sending data again. SenseFusion is checking it against the other "
            f"sensors before trusting it ({status[m].lower()}). Watch the comparison on "
            "Recovery & Trust.",
            PAGE_RECOVERY,
        )
    if flagged:
        m = flagged[0]
        why = "; ".join(reason_text(r) for r in result.reasons.get(m, [])) or "failed checks"
        text = (
            f"SenseFusion found a problem with {SENSOR_NAME[m]}: {why}. It no longer uses that "
            "sensor as evidence and estimates its readings instead. See how on Inside the Estimate."
        )
        if mystery_active:
            text += " Was it right? Reveal the mystery in the Evaluation view at the bottom."
        return text, PAGE_ESTIMATE
    if mystery_active:
        return (
            "A mystery failure is active, but SenseFusion has not found it yet. Press Step or Play "
            "to give it the next second of data.",
            None,
        )
    if result.decision.outcome.startswith("Cannot"):
        return (
            "All sensors look healthy, but the evidence does not single out one condition. "
            "See which "
            "sensor sets can tell these conditions apart on the Blind Spot Map.",
            PAGE_BLIND_SPOT,
        )
    return (
        "All three sensors are working, so the machine assessment in the tag below uses full "
        "evidence. "
        "Next: break a sensor in the Simulator panel, or press Mystery failure and see whether "
        "SenseFusion finds which sensor went wrong.",
        None,
    )


def quality_words(quality: float) -> str:
    """A sensor's quality score in words (1 = as typical as clean data, 0 = far from it)."""
    if quality >= 0.5:
        return "typical"
    if quality >= 0.1:
        return "less typical"
    return "unusual"
