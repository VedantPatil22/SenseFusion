"""Unit tests on the engine's contract that need no trained models."""

import inspect

from sensefusion import engine


def test_step_accepts_only_the_after_failure_window():
    # The true label and the hidden original signal can never be passed in (required test, guide 6).
    params = list(inspect.signature(engine.Engine.step).parameters)
    assert params == ["self", "window"]


def test_engine_constructor_takes_no_labels_or_hidden_data():
    params = set(inspect.signature(engine.Engine.__init__).parameters)
    assert params == {"self", "classifiers", "estimators", "health_reference", "calibration"}
