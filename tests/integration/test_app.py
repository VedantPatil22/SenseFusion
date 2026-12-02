"""Integration tests: the Streamlit app starts and states that it replays recorded data."""

from streamlit.testing.v1 import AppTest

from sensefusion import config


def test_app_starts_and_shows_replay_notice():
    at = AppTest.from_file(str(config.ROOT / "app.py")).run()
    assert not at.exception
    assert at.title[0].value == "SenseFusion"
    assert any("recorded lab data" in box.value for box in at.info)
