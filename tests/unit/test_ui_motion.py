"""Unit tests for the one-shot motion helpers in sensefusion.ui."""

from sensefusion import ui


def test_recovery_steps_fill_up_to_progress_and_animate_only_the_newest():
    html = ui.recovery_steps_html("Recovering 2/3", changed=True)
    assert html.count('<i class="on') == 2
    assert html.count("new") == 1
    assert ui.recovery_steps_html("Recovering 2/3", changed=False).count("new") == 0
    assert ui.recovery_steps_html("OK", changed=True) == ""


def test_pulse_colour_follows_the_new_status():
    assert ui.pulse_class("OK") == "pulse-ok"
    assert ui.pulse_class("Missing") == "pulse-bad"
    assert ui.pulse_class("Degraded") == "pulse-bad"
    assert ui.pulse_class("Recovering 1/3") == "pulse-rec"


def test_motion_is_switched_off_for_reduced_motion():
    css = ui.CSS
    assert "prefers-reduced-motion: reduce" in css
    assert "animation: none !important" in css
