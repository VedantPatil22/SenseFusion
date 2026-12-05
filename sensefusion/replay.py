"""Replay session for the demo: recorded lab data, played window by window, with injected failures.

This is the simulator around the engine. It owns the hidden truth (the recording's label and the
original signals before any failure) and keeps it **apart**: the engine only ever receives the
after-failure window, and the truth is exposed only for the "Evaluation view (not used by the
system)" on the Live Monitor.

Every recording is looped (each is only about 4.9 s long); the engine is told at every loop so its
repeat memory starts over (docs/DESIGN.md, DISCLOSURE.md).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sensefusion import config, data, hints
from sensefusion.failures import Failure, FailureKind, inject

SPEEDS = (1, 2, 4)  # windows per second the replay may run at (SECURITY_REVIEW S7)
MAX_PLAY_STEPS = 600  # auto-pause after this many windows of unattended play (~10 min at 1x)
MAX_EVENTS = 300
DEMO_SPLITS = ("tuning", "calibration")  # never train; test stays locked until the design freeze
# Mystery failures: ones the system is measured to catch (docs: results/health_metrics.json and
# consistency_metrics.json). Mild microphone noise is left out because it is usually missed.
MYSTERY_FAILURES = (
    ("disconnect", Failure(FailureKind.DISCONNECT)),
    ("noise", Failure(FailureKind.NOISE, 1.0)),
    ("stuck", Failure(FailureKind.STUCK)),
    ("packet loss", Failure(FailureKind.PACKET_LOSS, 0.2)),
    ("replay of an old window", Failure(FailureKind.REPLAY)),
)


def demo_recordings(splits: pd.DataFrame, frozen: bool = False) -> list[dict]:
    """Recordings the demo may replay. Before the design freeze: tuning and calibration (never
    trained on). After the freeze and the final test-set run: the held-out test recordings, which
    were never used to train, tune or calibrate anything."""
    chosen = ("test",) if frozen else DEMO_SPLITS
    rows = splits[splits["split"].isin(chosen)]
    return rows.sort_values(["class", "severity", "path"]).to_dict("records")


def _default_load(path: str) -> np.ndarray:
    return data.load_recording(config.DATA_DIR / path)


def split_modalities(window: np.ndarray) -> dict[str, np.ndarray]:
    return {
        m: window[:, [config.COLUMNS.index(c) for c in cols]].copy()
        for m, cols in config.MODALITIES.items()
    }


@dataclass(frozen=True)
class Truth:
    """Hidden from the system: shown only in the Evaluation view."""

    label: str
    severity: str
    path: str
    window: int
    original: Mapping[str, np.ndarray]


class ReplaySession:
    def __init__(
        self,
        engine,
        recordings: Sequence[dict],
        load_fn: Callable[[str], np.ndarray] | None = None,
        seed: int = config.RANDOM_SEED,
    ):
        if not recordings:
            raise ValueError("no recordings to replay")
        self.engine = engine
        self.recordings = list(recordings)
        self.load_fn = load_fn or _default_load
        self.rng = np.random.default_rng(seed)  # injected noise: seeded, reproducible
        # The mystery choice uses fresh randomness, or every visitor would get the same sequence.
        self.mystery_rng = np.random.default_rng()
        self.failures: dict[str, Failure] = {m: Failure() for m in config.MODALITIES}
        self.events: list[dict] = []
        self.playing = False
        self.interval_s = 1.0
        self.play_steps = 0
        self.last_result = None
        self.last_truth: Truth | None = None
        self.mystery: dict | None = None
        # What changed in the last window, so the page animates only that (one-shot motion).
        self.changed: set[str] = set()
        self.verdict_changed = False
        self.history: list[dict] = []
        self.select(0)

    # --- position ---------------------------------------------------------------------------

    @property
    def recording(self) -> dict:
        return self.recordings[self.index]

    @property
    def position(self) -> str:
        # Visitors see seconds, not "windows": each window is about one second of recording.
        return f"pass {self.loops + 1}, second {self.window_index + 1} of {len(self._windows)}"

    def select(self, index: int) -> None:
        self.index = int(index)
        self._windows = data.windows(self.load_fn(self.recording["path"]))
        self.window_index = 0
        self.loops = 0
        self._previous: dict[str, np.ndarray] = {}
        self.history = []
        self.engine.new_recording()
        # Neutral name only: the file path contains the true condition (evaluation view only).
        self.log(f"recording selected: {self.recording.get('name', f'recording {self.index + 1}')}")

    # --- controls -----------------------------------------------------------------------------

    def set_failure(self, modality: str, failure: Failure) -> None:
        if modality not in config.MODALITIES:
            raise ValueError(f"unknown sensor {modality!r}")
        self.failures[modality] = failure
        level = (
            f" (level {failure.level:g})"
            if failure.kind in (FailureKind.NOISE, FailureKind.PACKET_LOSS)
            else ""
        )
        self.log(f"{modality}: failure injected: {failure.kind.value}{level}")

    def restore(self, modality: str) -> None:
        self.failures[modality] = Failure()
        if self.mystery and self.mystery["sensor"] == modality:
            self.mystery = None
        self.log(f"{modality}: restored (injected failure removed)")

    def mystery_failure(self) -> None:
        """Break one random sensor in a random way without saying which, so the visitor can see
        whether SenseFusion finds it from the signals alone."""
        self.failures = {m: Failure() for m in config.MODALITIES}
        sensor = list(config.MODALITIES)[int(self.mystery_rng.integers(len(config.MODALITIES)))]
        kind, failure = MYSTERY_FAILURES[int(self.mystery_rng.integers(len(MYSTERY_FAILURES)))]
        self.failures[sensor] = failure
        self.mystery = {"sensor": sensor, "kind": kind}
        self.log(
            "mystery failure injected into one sensor (hidden; reveal it in the Evaluation view)"
        )

    def reveal_mystery(self) -> str:
        if not self.mystery:
            return "No mystery failure is active."
        kind, sensor = self.mystery["kind"], self.mystery["sensor"]
        return f"The mystery failure was: {kind} on the {sensor} sensor."

    def restore_all(self) -> None:
        self.failures = {m: Failure() for m in config.MODALITIES}
        self.mystery = None
        self.log("all sensors restored (injected failures removed)")

    def set_speed(self, windows_per_second: int) -> None:
        if windows_per_second not in SPEEDS:
            raise ValueError(f"speed must be one of {SPEEDS}")
        self.interval_s = 1.0 / windows_per_second

    def play(self) -> None:
        self.playing = True
        self.play_steps = 0

    def pause(self) -> None:
        self.playing = False

    def tick(self):
        """One timed step while playing; pauses itself after MAX_PLAY_STEPS."""
        if not self.playing:
            return None
        result = self.advance()
        self.play_steps += 1
        if self.play_steps >= MAX_PLAY_STEPS:
            self.playing = False
            self.log("replay paused automatically (time limit); press Play to continue")
        return result

    def reset(self) -> None:
        """Reset session: fresh engine state (trust, ranges, repeat memory) and no failures."""
        self.engine.reset()
        self.failures = {m: Failure() for m in config.MODALITIES}
        self.mystery = None
        self.playing = False
        self.events = []
        self.select(self.index)
        self.log("session reset")

    # --- the replay itself --------------------------------------------------------------------

    def advance(self):
        w = self.window_index
        original = split_modalities(self._windows[w])
        signals = {
            m: inject(original[m], self.failures[m], self.rng, previous=self._previous.get(m))
            if not (self.failures[m].kind is FailureKind.REPLAY and m not in self._previous)
            else original[m].copy()
            for m in config.MODALITIES
        }
        result = self.engine.step(signals)
        self.last_sent = signals  # what the system received (for display)
        self.last_truth = Truth(
            label=self.recording["class"],
            severity=self.recording["severity"],
            path=self.recording["path"],
            window=w,
            original=original,
        )
        self._log_changes(self.last_result, result)
        self._track_changes(self.last_result, result)
        self.last_result = result
        self._previous = original
        status = getattr(result, "status", None)
        if status is not None:
            self.history.append(
                {
                    "step": len(self.history),
                    "status": dict(status),
                    "outcome": result.decision.outcome,
                    "inferred": {m: dict(v.values) for m, v in result.inferred.items()},
                    "inferred_lower": {m: dict(v.lower) for m, v in result.inferred.items()},
                    "inferred_upper": {m: dict(v.upper) for m, v in result.inferred.items()},
                    "observed": {m: dict(v.values) for m, v in result.observed.items()},
                }
            )
            self.history = self.history[-120:]
        self.window_index += 1
        if self.window_index >= len(self._windows):
            self.window_index = 0
            self.loops += 1
            self.engine.loop_restart()  # same recording again: keep history, clear repeat memory
        return result

    # --- event log ----------------------------------------------------------------------------

    def log(self, event: str) -> None:
        stamp = (
            f"Pass {getattr(self, 'loops', 0) + 1}, second {getattr(self, 'window_index', 0) + 1}"
        )
        self.events.append({"at": stamp, "event": event})
        self.events = self.events[-MAX_EVENTS:]

    def _track_changes(self, before, after) -> None:
        new = getattr(after, "status", None) or {}
        old = getattr(before, "status", None) or {}
        self.changed = {m for m, s in new.items() if old.get(m) != s}
        old_outcome = getattr(getattr(before, "decision", None), "outcome", None)
        new_outcome = getattr(getattr(after, "decision", None), "outcome", None)
        self.verdict_changed = new_outcome is not None and old_outcome != new_outcome

    def _log_changes(self, before, after) -> None:
        new = getattr(after, "status", None)
        if new is None:
            return
        old = getattr(before, "status", {}) or {}
        for m, s in new.items():
            if old.get(m) != s:
                reasons = after.reasons.get(m, []) if s != "OK" else []
                why = ", ".join(hints.reason_text(x) for x in reasons)
                change = f"{old[m]} → {s}" if m in old else s  # first second: just the status
                self.log(f"{m}: {change}" + (f" ({why})" if why else ""))
        if (
            getattr(before, "decision", None) is None
            or before.decision.outcome != after.decision.outcome
        ):
            self.log(f"assessment: {after.decision.outcome}")
