"""Unit tests for sensefusion.replay: the demo's replay session (no Streamlit, no real data)."""

import inspect

import numpy as np
import pytest

from sensefusion import config, replay
from sensefusion.failures import Failure, FailureKind

N = config.WINDOW_SAMPLES * config.WINDOWS_PER_RECORDING


class FakeEngine:
    def __init__(self):
        self.windows, self.new_recordings, self.resets = [], 0, 0

    def step(self, window):
        self.windows.append({m: (None if s is None else s.copy()) for m, s in window.items()})
        return f"result-{len(self.windows)}"

    def new_recording(self):
        self.new_recordings += 1

    def loop_restart(self):
        self.loop_restarts = getattr(self, "loop_restarts", 0) + 1

    def reset(self):
        self.resets += 1


RECORDINGS = [
    {"path": "normal/a.csv", "class": "normal", "severity": "none", "split": "tuning"},
    {
        "path": "imbalance/10g/b.csv",
        "class": "imbalance",
        "severity": "10g",
        "split": "calibration",
    },
]


def _load(path):
    seed = 0 if path.startswith("normal") else 1
    return np.random.default_rng(seed).normal(size=(N, len(config.COLUMNS))).astype(np.float32)


@pytest.fixture
def session():
    return replay.ReplaySession(FakeEngine(), RECORDINGS, load_fn=_load, seed=0)


def test_demo_uses_test_recordings_once_the_design_is_frozen():
    # After the freeze and the one test-set run, the demo replays the held-out test recordings:
    # the system never trained, tuned or calibrated on them.
    import pandas as pd

    splits = pd.DataFrame(
        {
            "path": ["a", "b", "c", "d"],
            "class": ["normal"] * 4,
            "severity": ["none"] * 4,
            "split": ["train", "tuning", "calibration", "test"],
        }
    )
    assert [r["path"] for r in replay.demo_recordings(splits, frozen=True)] == ["d"]


def test_demo_recordings_exclude_train_and_locked_test_splits():
    import pandas as pd

    splits = pd.DataFrame(
        {
            "path": ["a", "b", "c", "d"],
            "class": ["normal"] * 4,
            "severity": ["none"] * 4,
            "split": ["train", "tuning", "calibration", "test"],
        }
    )
    assert [r["path"] for r in replay.demo_recordings(splits)] == ["b", "c"]


def test_advance_steps_through_windows_and_loops(session):
    for _ in range(config.WINDOWS_PER_RECORDING):
        session.advance()
    assert session.window_index == 0
    assert session.loops == 1
    assert session.engine.new_recordings == 1  # only on selection: history survives a loop
    assert session.engine.loop_restarts == 1  # a loop only clears the repeat memory
    session.advance()
    assert session.window_index == 1


def test_engine_receives_only_the_after_failure_window(session):
    session.set_failure("sound", Failure(FailureKind.DISCONNECT))
    session.advance()
    sent = session.engine.windows[-1]
    assert set(sent) == set(config.MODALITIES)
    assert sent["sound"] is None
    # the hidden original and the label are kept for the evaluation view only
    truth = session.last_truth
    assert truth.label == "normal"
    assert truth.original["sound"] is not None


def test_engine_step_signature_cannot_take_the_label():
    params = list(inspect.signature(FakeEngine.step).parameters)
    assert params == ["self", "window"]  # mirrors the real Engine contract


def test_noise_failure_changes_only_its_sensor(session):
    session.set_failure("vibration", Failure(FailureKind.NOISE, 2.0))
    session.advance()
    sent, truth = session.engine.windows[-1], session.last_truth
    assert not np.array_equal(sent["vibration"], truth.original["vibration"])
    np.testing.assert_array_equal(sent["sound"], truth.original["sound"])


def test_restore_clears_the_failure(session):
    session.set_failure("speed", Failure(FailureKind.STUCK))
    session.restore("speed")
    assert session.failures["speed"].kind is FailureKind.NONE
    session.advance()
    np.testing.assert_array_equal(
        session.engine.windows[-1]["speed"], session.last_truth.original["speed"]
    )


def test_selecting_a_recording_restarts_at_window_zero(session):
    session.advance()
    session.select(1)
    assert session.window_index == 0
    assert session.recording["path"] == "imbalance/10g/b.csv"
    assert session.engine.new_recordings == 2


def test_failure_changes_are_logged(session):
    session.set_failure("sound", Failure(FailureKind.NOISE, 1.0))
    session.restore("sound")
    events = [e["event"] for e in session.events]
    assert any("noise" in e for e in events) and any("restored" in e for e in events)


def test_event_log_never_reveals_the_true_condition():
    recs = [dict(r, name=f"Recording {i + 1:02d}") for i, r in enumerate(RECORDINGS)]
    s = replay.ReplaySession(FakeEngine(), recs, load_fn=_load, seed=0)
    s.select(1)
    s.advance()
    text = " ".join(e["event"] for e in s.events).lower()
    assert "imbalance" not in text and "normal" not in text and ".csv" not in text
    assert "recording 02" in text


def test_play_auto_pauses_after_the_limit(session):
    # SECURITY_REVIEW S7: an unattended tab must not replay forever
    session.play()
    for _ in range(replay.MAX_PLAY_STEPS):
        session.tick()
    assert not session.playing
    assert any("paused automatically" in e["event"] for e in session.events)


def test_speed_is_limited_to_allowed_values(session):
    with pytest.raises(ValueError):
        session.set_speed(50)
    session.set_speed(2)
    assert session.interval_s == pytest.approx(1.0 / 2)


def test_reset_session_clears_engine_and_failures(session):
    session.set_failure("sound", Failure(FailureKind.DISCONNECT))
    session.advance()
    session.reset()
    assert session.engine.resets == 1
    assert all(f.kind is FailureKind.NONE for f in session.failures.values())
    assert session.window_index == 0


def test_mystery_failure_breaks_one_sensor_without_saying_which(session):
    session.mystery_failure()
    broken = [m for m, f in session.failures.items() if f.kind is not FailureKind.NONE]
    assert len(broken) == 1
    assert session.mystery is not None
    text = " ".join(e["event"] for e in session.events).lower()
    for m in config.MODALITIES:
        assert m not in text  # the log must not give the sensor away
    for kind in ("disconnect", "noise", "stuck", "packet", "replay"):
        assert kind not in text
    assert "mystery" in text


def test_mystery_failure_is_one_the_system_can_be_expected_to_catch(session):
    allowed = {k for k, _ in replay.MYSTERY_FAILURES}
    for seed in range(30):
        s = replay.ReplaySession(FakeEngine(), RECORDINGS, load_fn=_load, seed=seed)
        s.mystery_failure()
        assert s.mystery["kind"] in allowed
        assert s.mystery["sensor"] in config.MODALITIES


def test_reveal_names_the_sensor_and_failure(session):
    session.mystery_failure()
    text = session.reveal_mystery()
    assert session.mystery["sensor"] in text.lower()


def test_restore_all_clears_failures_and_the_mystery(session):
    session.mystery_failure()
    session.restore_all()
    assert all(f.kind is FailureKind.NONE for f in session.failures.values())
    assert session.mystery is None


def test_event_log_uses_plain_reasons_not_check_names():
    from types import SimpleNamespace

    from sensefusion.types import Decision

    class StatusEngine(FakeEngine):
        def step(self, window):
            super().step(window)
            return SimpleNamespace(
                status={"vibration": "Degraded", "sound": "OK", "speed": "OK"},
                reasons={"vibration": ["complete"], "sound": [], "speed": []},
                decision=Decision("Cannot determine", (), "", ""),
                inferred={},
                observed={},
            )

    s = replay.ReplaySession(StatusEngine(), RECORDINGS, load_fn=_load, seed=0)
    s.advance()
    text = " ".join(e["event"] for e in s.events)
    assert "samples lost" in text and "(complete)" not in text


def test_session_records_what_changed_so_only_that_animates():
    from types import SimpleNamespace

    from sensefusion.types import Decision

    statuses = [
        {"vibration": "OK", "sound": "OK", "speed": "OK"},
        {"vibration": "OK", "sound": "Missing", "speed": "OK"},
        {"vibration": "OK", "sound": "Missing", "speed": "OK"},
    ]
    outcomes = ["Likely normal", "Cannot determine", "Cannot determine"]

    class ChangingEngine(FakeEngine):
        def step(self, window):
            super().step(window)
            i = len(self.windows) - 1
            return SimpleNamespace(
                status=statuses[min(i, 2)],
                reasons={m: [] for m in config.MODALITIES},
                decision=Decision(outcomes[min(i, 2)], (), "", ""),
                inferred={},
                observed={},
            )

    s = replay.ReplaySession(ChangingEngine(), RECORDINGS, load_fn=_load, seed=0)
    s.advance()
    assert s.changed == set(config.MODALITIES) and s.verdict_changed  # first window: all new
    s.advance()
    assert s.changed == {"sound"} and s.verdict_changed
    s.advance()
    assert s.changed == set() and not s.verdict_changed  # nothing new: nothing moves


def test_each_visitor_gets_a_different_mystery():
    # A fixed seed gave every visitor the same first mystery (packet loss on vibration), so it
    # was not a mystery to anyone who had seen it once. The choice now draws fresh randomness;
    # injected noise stays seeded and reproducible.
    firsts = set()
    for _ in range(30):
        s = replay.ReplaySession(FakeEngine(), RECORDINGS, load_fn=_load, seed=0)
        s.mystery_failure()
        firsts.add((s.mystery["sensor"], s.mystery["kind"]))
    assert len(firsts) > 3
