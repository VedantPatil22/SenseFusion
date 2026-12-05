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


def test_numbers_in_a_row_share_the_same_decimals():
    # estimate 0.99 with range 0.972-1.01 used to print as "0.99", "0.972 to 1.01"
    assert ui.row_numbers(0.99, 0.972, 1.01) == ("0.99", "0.97", "1.01")
    assert ui.row_numbers(0.0475, 0.03, 0.065) == ("0.0475", "0.0300", "0.0650")
    assert ui.row_numbers(33.9, 0.0, 192.0) == ("33.9", "0.0", "192.0")


def test_estimate_table_right_aligns_numbers():
    from sensefusion.types import InferredFeatures

    est = InferredFeatures(
        "speed",
        {"speed.rotation_hz": 30.0},
        {"speed.rotation_hz": 29.5},
        {"speed.rotation_hz": 30.5},
        "history",
        (),
        feature_estimator={"speed.rotation_hz": "history"},
    )
    html = ui.inferred_table(est, ["speed.rotation_hz"])
    assert 'class="num' in html and "29.5" in html and "30.5" in html


def test_sidebar_shows_the_project_name_above_the_pages():
    # The sidebar's logo slot was empty space above "Home"; it now carries the name.
    assert '[data-testid="stLogoSpacer"]::before' in ui.CSS
    assert 'content: "SenseFusion"' in ui.CSS
