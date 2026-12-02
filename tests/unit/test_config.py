"""Unit tests: configuration invariants that later phases rely on."""

import math

from sensefusion import config


def test_modalities_partition_columns_exactly_once():
    channels = [c for cols in config.MODALITIES.values() for c in cols]
    assert sorted(channels) == sorted(config.COLUMNS)
    assert len(channels) == len(set(channels))


def test_at_least_three_modalities():
    assert len(config.MODALITIES) >= 3


def test_vibration_and_sound_do_not_use_tachometer():
    assert "tachometer" not in config.MODALITIES["vibration"]
    assert "tachometer" not in config.MODALITIES["sound"]


def test_calibration_count_supports_conformal_level():
    n = config.SPLIT_COUNTS["calibration"]
    k = math.ceil(round((n + 1) * config.CONFORMAL_LEVEL, 9))  # round guards float error
    assert k <= n


def test_window_divides_recording_evenly():
    assert config.WINDOW_SAMPLES * config.WINDOWS_PER_RECORDING == config.RECORDING_SAMPLES


def test_split_names_are_the_four_required_sets():
    assert set(config.SPLIT_COUNTS) == {"train", "tuning", "calibration", "test"}
