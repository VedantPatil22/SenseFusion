"""Unit tests for the cross-sensor consistency check (SECURITY_REVIEW S24, S25, S1)."""

import math

import pytest

from sensefusion import consistency


def test_score_is_mean_distance_in_range_units_capped():
    observed = {"f1": 1.0, "f2": 10.0, "f3": 5.0}
    estimate = {"f1": 1.5, "f2": 0.0, "f3": 5.0}
    half = {"f1": 1.0, "f2": 1.0, "f3": 2.0}
    # |0.5|/1 = 0.5 ; |10|/1 = 10 -> capped at CAP ; 0
    expected = (0.5 + consistency.CAP + 0.0) / 3
    assert consistency.score(observed, estimate, half) == pytest.approx(expected)


def test_score_ignores_unknown_and_infinite_range_features():
    observed = {"f1": 1.0, "f2": 3.0, "f3": 7.0}
    estimate = {"f1": 1.0, "f2": float("nan"), "f3": 0.0}
    half = {"f1": 1.0, "f2": 1.0, "f3": math.inf}
    assert consistency.score(observed, estimate, half) == 0.0


def test_score_is_nan_when_nothing_comparable():
    assert math.isnan(consistency.score({"f": 1.0}, {"f": float("nan")}, {"f": 1.0}))


def _scores(bad: set[str]):
    """A sensor looks inconsistent when it is bad, or when it is predicted from a bad sensor."""

    def score(target, sources):
        return 5.0 if target in bad or bad & set(sources) else 0.1

    return score


def test_with_three_sensors_only_the_worst_one_is_demoted():
    def score(target, sources):
        if target == "sound":
            return 9.0
        return 3.0 if "sound" in sources else 0.1

    demoted = consistency.resolve({"vibration", "sound", "speed"}, score, lambda t, s: 2.0)
    assert demoted == {"sound": "inconsistent with other sensors"}


def test_a_bad_sensor_does_not_get_healthy_ones_demoted():
    # Estimates made FROM the bad microphone are wrong too, and look even worse than the microphone
    # itself. Checking each sensor against one other sensor at a time must still single out sound.
    def score(target, sources):
        if target == "sound":
            return 4.0
        return 5.0 if "sound" in sources else 0.1

    demoted = consistency.resolve({"vibration", "sound", "speed"}, score, lambda t, s: 2.0)
    assert demoted == {"sound": "inconsistent with other sensors"}


def test_at_most_one_sensor_demoted_when_three_were_healthy():
    # After the bad microphone is removed, the weaker vibration/speed pair disagrees a little.
    # Single-fault assumption: do not throw away both healthy sensors as well.
    def score(target, sources):
        if target == "sound":
            return 9.0
        return 5.0 if "sound" in sources else 3.0

    demoted = consistency.resolve({"vibration", "sound", "speed"}, score, lambda t, s: 2.0)
    assert demoted == {"sound": "inconsistent with other sensors"}


def test_uninformative_judges_are_ignored():
    # An estimator too weak to judge (infinite threshold) must neither flag nor vouch for a sensor.
    def score(target, sources):
        return 9.0 if target == "vibration" else 0.1

    def threshold(target, sources):
        return math.inf if sources == ("speed",) else 2.0

    # vibration judged by sound -> flagged; the weak speed judge does not vouch for it
    demoted = consistency.resolve({"vibration", "sound", "speed"}, score, threshold)
    assert demoted == {"vibration": "inconsistent with other sensors"}
    # with only speed left to judge vibration, nothing can be concluded about vibration
    assert consistency.resolve({"vibration", "speed"}, score, threshold) == {}


def test_consistent_sensors_are_left_alone():
    demoted = consistency.resolve({"vibration", "sound", "speed"}, _scores(set()), lambda t, s: 2.0)
    assert demoted == {}


def test_two_disagreeing_sensors_are_both_flagged():
    demoted = consistency.resolve({"vibration", "sound"}, _scores({"sound"}), lambda t, s: 2.0)
    assert set(demoted) == {"vibration", "sound"}
    assert all("cannot tell which" in r for r in demoted.values())


def test_a_single_sensor_cannot_be_checked():
    assert consistency.resolve({"sound"}, _scores({"sound"}), lambda t, s: 2.0) == {}


def test_nan_scores_do_not_demote():
    demoted = consistency.resolve(
        {"vibration", "sound"}, lambda t, s: float("nan"), lambda t, s: 2.0
    )
    assert demoted == {}
