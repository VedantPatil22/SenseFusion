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
    assert d.next_action.startswith("No action needed")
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


def test_next_action_fits_the_condition():
    actions = {
        c: decision.decide(ALL_OK, ("vibration", "sound", "speed"), (c,), None).next_action
        for c in ("imbalance", "horizontal-misalignment", "vertical-misalignment")
    }
    assert "balance" in actions["imbalance"].lower()
    assert "alignment" in actions["horizontal-misalignment"].lower()
    assert "alignment" in actions["vertical-misalignment"].lower()
    assert all(a.startswith("Plan an inspection") for a in actions.values())


def test_verify_manually_combines_the_machine_check_and_the_sensor_repair():
    statuses = {"vibration": OK, "sound": DEG, "speed": OK}
    d = decision.decide(statuses, ("vibration", "speed"), ("imbalance",), None)
    assert "balance" in d.next_action.lower() and "sound" in d.next_action


def test_every_condition_has_a_plain_explanation():
    from sensefusion import config

    for c in config.CLASSES:
        assert len(decision.CONDITION_EXPLANATION[c]) > 30
    assert "more than one" in decision.explain("Cannot determine", ("a", "b")).lower()
    assert "no usable" in decision.explain("Cannot determine", ()).lower()
    assert "balance" in decision.explain("Likely imbalance", ("imbalance",)).lower()
