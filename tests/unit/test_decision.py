"""Unit tests for sensefusion.decision: the guide's decision table (3.8) and sensor suggestion."""

from sensefusion import decision
from sensefusion.types import SensorStatus

OK, DEG, MISS = SensorStatus.OK, SensorStatus.DEGRADED, SensorStatus.MISSING
ALL_OK = {"vibration": OK, "sound": OK, "speed": OK}


def test_no_usable_sensor_cannot_determine():
    d = decision.decide({"vibration": MISS, "sound": MISS, "speed": MISS}, (), (), None)
    assert d.outcome == "Cannot determine"
    assert "Restore sensors" in d.next_action
    assert d.evidence.startswith("none")


def test_unfamiliar_input_cannot_determine():
    d = decision.decide(ALL_OK, ("vibration", "sound", "speed"), ("normal",), None, unfamiliar=True)
    assert d.outcome == "Cannot determine"
    assert "manually" in d.next_action


def test_empty_fault_set_cannot_determine():
    d = decision.decide(ALL_OK, ("vibration", "sound", "speed"), (), None)
    assert d.outcome == "Cannot determine"


def test_several_candidates_cannot_determine_and_suggests_sensor():
    statuses = {"vibration": MISS, "sound": OK, "speed": OK}
    d = decision.decide(statuses, ("sound", "speed"), ("imbalance", "normal"), "vibration")
    assert d.outcome == "Cannot determine"
    assert d.candidates == ("imbalance", "normal")
    assert d.suggested_sensor == "vibration"
    assert "vibration" in d.next_action


def test_several_candidates_without_a_helpful_sensor_says_so():
    d = decision.decide(ALL_OK, ("vibration", "sound", "speed"), ("imbalance", "normal"), None)
    assert d.suggested_sensor is None
    assert "no other sensor" in d.next_action.lower()


def test_one_class_with_a_sensor_not_ok_is_likely_but_verify():
    statuses = {"vibration": OK, "sound": DEG, "speed": OK}
    d = decision.decide(statuses, ("vibration", "speed"), ("imbalance",), None)
    assert d.outcome == "Likely imbalance, verify manually"
    assert "sound" in d.next_action
    assert d.evidence.startswith("partial (2 of 3")


def test_one_class_all_sensors_ok_is_likely():
    d = decision.decide(ALL_OK, ("vibration", "sound", "speed"), ("normal",), None)
    assert d.outcome == "Likely normal"
    assert d.next_action == "Follow normal inspection procedure"
    assert d.evidence.startswith("strong (3 of 3")


def test_suggestion_picks_the_sensor_that_most_often_singles_out_the_truth():
    # tuning records: (true class, fault set) for each sensor combination
    separation = {
        "sound": [("a", ("a", "b")), ("b", ("a", "b"))],
        "vibration+sound": [("a", ("a",)), ("b", ("b",))],
        "sound+speed": [("a", ("a", "b")), ("b", ("a", "b"))],
    }
    sensor, share = decision.suggest_sensor(
        ("sound",), ("a", "b"), ("vibration", "speed"), separation
    )
    assert sensor == "vibration"
    assert share == 1.0


def test_no_suggestion_when_no_sensor_improves_on_the_current_set():
    separation = {
        "sound": [("a", ("a",)), ("b", ("a", "b"))],
        "vibration+sound": [("a", ("a",)), ("b", ("a", "b"))],
    }
    assert decision.suggest_sensor(("sound",), ("a", "b"), ("vibration",), separation) == (
        None,
        0.5,
    )
