"""Unit tests for sensefusion.hints: the Live Monitor's next-step guide for first-time visitors."""

from types import SimpleNamespace

from sensefusion import hints
from sensefusion.types import Decision

ALL = ("vibration", "sound", "speed")


def _result(status, usable, outcome="Likely normal"):
    return SimpleNamespace(
        status=status,
        usable=usable,
        reasons={m: (["connected"] if status[m] == "Missing" else []) for m in ALL},
        decision=Decision(outcome, (), "", ""),
    )


def test_all_healthy_suggests_breaking_a_sensor_or_a_mystery_failure():
    r = _result(dict.fromkeys(ALL, "OK"), ALL)
    text, page = hints.next_step(r, mystery_active=False)
    assert "Mystery failure" in text and page is None


def test_healthy_sensors_are_never_described_as_a_healthy_machine():
    r = _result(dict.fromkeys(ALL, "OK"), ALL, outcome="Likely imbalance")
    text, _ = hints.next_step(r, mystery_active=False)
    assert "Everything looks healthy" not in text
    assert "sensors are working" in text and "machine" in text


def test_quality_score_in_plain_words():
    assert hints.quality_words(0.8) == "typical"
    assert hints.quality_words(0.3) == "less typical"
    assert hints.quality_words(0.05) == "unusual"


def test_missing_sensor_points_to_inside_the_estimate():
    status = {"vibration": "Missing", "sound": "OK", "speed": "OK"}
    text, page = hints.next_step(_result(status, ("sound", "speed")), mystery_active=False)
    assert "Vibration" in text and "no data received" in text
    assert page == "views/estimate.py"


def test_recovering_sensor_points_to_recovery_and_trust():
    status = {"vibration": "Recovering 1/3", "sound": "OK", "speed": "OK"}
    text, page = hints.next_step(_result(status, ("sound", "speed")), mystery_active=False)
    assert "checking" in text.lower() and page == "views/recovery.py"


def test_cannot_determine_points_to_the_blind_spot_map():
    r = _result(dict.fromkeys(ALL, "OK"), ALL, outcome="Cannot determine")
    _, page = hints.next_step(r, mystery_active=False)
    assert page == "views/blind_spot.py"


def test_mystery_not_found_yet_says_so_without_revealing():
    r = _result(dict.fromkeys(ALL, "OK"), ALL)
    text, _ = hints.next_step(r, mystery_active=True)
    assert "has not found" in text.lower()
    for m in ALL:
        assert m not in text.lower()
