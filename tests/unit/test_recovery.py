"""Unit tests for sensefusion.recovery: clean-window counter, trust and range adaptation (3.9)."""

import pytest

from sensefusion import recovery

KEY = ("sound", ("vibration", "speed"))


def _cmp(inside: bool, feature: str = "sound.rms") -> recovery.Comparison:
    return recovery.Comparison(feature=feature, inside=inside, error=0.1)


def test_trust_starts_at_one_half_and_uses_laplace_rule():
    t = recovery.RecoveryTracker(n_calibration=36)
    assert t.trust(KEY) == (0.5, 0)
    t.sensor_lost("sound")
    t.observe("sound", clean=True, key=KEY, comparisons=[_cmp(True), _cmp(True), _cmp(False)])
    assert t.trust(KEY) == (pytest.approx((2 + 1) / (3 + 2)), 3)


def test_three_consecutive_clean_windows_are_needed():
    t = recovery.RecoveryTracker(n_calibration=36)
    t.sensor_lost("sound")
    assert t.observe("sound", True, KEY, [_cmp(True)]) == 1
    assert t.observe("sound", True, KEY, [_cmp(True)]) == 2
    assert t.is_recovering("sound")
    assert t.observe("sound", True, KEY, [_cmp(True)]) == recovery.REQUIRED_CLEAN
    assert not t.is_recovering("sound")


def test_faulty_returned_sensor_does_not_update_trust_and_restarts_count():
    t = recovery.RecoveryTracker(n_calibration=36)
    t.sensor_lost("sound")
    t.observe("sound", True, KEY, [_cmp(True)])
    before = t.trust(KEY)
    assert t.observe("sound", clean=False, key=KEY, comparisons=[_cmp(False)]) == 0
    assert t.trust(KEY) == before
    assert t.is_recovering("sound")


def test_outside_range_widens_and_inside_narrows_the_range():
    t = recovery.RecoveryTracker(n_calibration=36, gamma=0.02)
    a0 = t.alpha(KEY, "sound.rms")
    assert a0 == pytest.approx(0.1)
    t.sensor_lost("sound")
    t.observe("sound", True, KEY, [_cmp(False)])  # err = 1 -> alpha down -> wider range
    assert t.alpha(KEY, "sound.rms") == pytest.approx(0.1 + 0.02 * (0.1 - 1))
    t.observe("sound", True, KEY, [_cmp(True)])  # err = 0 -> alpha up a little
    assert t.alpha(KEY, "sound.rms") == pytest.approx(0.1 - 0.018 + 0.002)


def test_alpha_stays_within_what_the_calibration_count_supports():
    t = recovery.RecoveryTracker(n_calibration=36, gamma=0.5)
    t.sensor_lost("sound")
    for _ in range(3):
        t.observe("sound", True, KEY, [_cmp(False)])
    assert t.alpha(KEY, "sound.rms") == pytest.approx(1 / 37)


def test_a_sensor_that_was_never_lost_is_not_recovering():
    t = recovery.RecoveryTracker(n_calibration=36)
    assert not t.is_recovering("sound")
    assert t.observe("sound", True, KEY, [_cmp(True)]) == 0
    assert t.trust(KEY) == (0.5, 0)


def test_reset_clears_trust_alpha_and_progress():
    t = recovery.RecoveryTracker(n_calibration=36)
    t.sensor_lost("sound")
    t.observe("sound", True, KEY, [_cmp(False)])
    t.reset()
    assert t.trust(KEY) == (0.5, 0)
    assert t.alpha(KEY, "sound.rms") == pytest.approx(0.1)
    assert not t.is_recovering("sound")


def test_trust_table_lists_every_key_with_counts():
    t = recovery.RecoveryTracker(n_calibration=36)
    t.sensor_lost("sound")
    t.observe("sound", True, KEY, [_cmp(True), _cmp(False, "sound.zcr_hz")])
    rows = t.trust_table()
    assert rows == [
        {
            "target": "sound",
            "sources": ("vibration", "speed"),
            "hits": 1,
            "compared": 2,
            "trust": pytest.approx(2 / 4),
        }
    ]


def test_adapted_ranges_list_alpha_changes_only():
    t = recovery.RecoveryTracker(n_calibration=36)
    t.sensor_lost("sound")
    t.observe("sound", True, KEY, [_cmp(False)])
    rows = t.adapted()
    assert len(rows) == 1
    assert rows[0]["feature"] == "sound.rms"
    assert rows[0]["alpha_before"] == pytest.approx(0.1)
    assert rows[0]["alpha_now"] < 0.1


def test_log_keeps_each_comparison_for_display():
    t = recovery.RecoveryTracker(n_calibration=36)
    t.sensor_lost("sound")
    t.observe("sound", True, KEY, [recovery.Comparison("sound.rms", True, 0.1, 1.2, 1.3)])
    entry = next(e for e in t.log if "comparisons" in e)
    assert entry["comparisons"] == [
        {"feature": "sound.rms", "inside": True, "error": 0.1, "estimate": 1.2, "actual": 1.3}
    ]


def test_returned_sensor_is_never_used_to_estimate_itself():
    with pytest.raises(ValueError, match="itself"):
        recovery.RecoveryTracker(n_calibration=36).observe(
            "sound", True, ("sound", ("sound", "speed")), [_cmp(True)]
        )
