"""Unit tests for sensefusion.features, using small signals built in the test (never saved)."""

import numpy as np
import pytest

from sensefusion import config, features

FS = config.SAMPLE_RATE_HZ
N = config.WINDOW_SAMPLES
T = np.arange(N) / FS
# A tone with exactly 40 whole cycles per window, so textbook sine values hold exactly.
F_WHOLE = 40 * FS / N  # 40.96 Hz


def _sine(freq: float, amp: float = 1.0, offset: float = 0.0) -> np.ndarray:
    return (offset + amp * np.sin(2 * np.pi * freq * T)).astype(np.float32)


def _tach(rot_hz: float) -> np.ndarray:
    """One rectangular pulse per revolution, 0 V low and 5 V high."""
    phase = (T * rot_hz) % 1.0
    return np.where(phase < 0.1, 5.0, 0.0).astype(np.float32)


def _window(rot_hz: float = 30.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.normal(scale=0.1, size=(N, len(config.COLUMNS))).astype(np.float32)
    w[:, 0] = _tach(rot_hz)
    return w


# --- single-channel maths ----------------------------------------------------------------------


def test_rms_ignores_dc_offset():
    f = features.channel_features(_sine(F_WHOLE, amp=2.0, offset=3.0))
    assert f["rms"] == pytest.approx(2.0 / np.sqrt(2), rel=1e-3)


def test_peak_to_peak_and_crest_factor_of_sine():
    f = features.channel_features(_sine(F_WHOLE, amp=2.0))
    assert f["p2p"] == pytest.approx(4.0, rel=1e-3)
    assert f["crest"] == pytest.approx(np.sqrt(2), rel=1e-3)


def test_kurtosis_of_sine_is_1_5():
    # Pearson kurtosis of a pure sine is 1.5 (Gaussian noise would be 3).
    assert features.channel_features(_sine(F_WHOLE))["kurtosis"] == pytest.approx(1.5, rel=1e-3)


def test_dominant_frequency_finds_the_tone():
    assert features.channel_features(_sine(47.0))["dominant_hz"] == pytest.approx(47.0, abs=1.5)


def test_band_powers_put_energy_in_the_right_band():
    f = features.channel_features(_sine(3000.0))
    # 3 kHz sits in the 1-5 kHz band: its relative log-power is ~0, the others are very negative.
    assert f["band_1000_5000"] == pytest.approx(0.0, abs=0.01)
    assert f["band_0_200"] < -3


def test_flat_signal_gives_finite_features():
    f = features.channel_features(np.zeros(N, dtype=np.float32))
    assert all(np.isfinite(v) for v in f.values())


# --- sound and speed ---------------------------------------------------------------------------


def test_zero_crossing_rate_of_sine():
    # A sine at f Hz crosses zero 2f times per second.
    f = features.sound_features(_sine(100.0)[:, None])
    assert f["zcr_hz"] == pytest.approx(200.0, rel=0.02)


def test_spectral_centroid_of_single_tone():
    assert features.sound_features(_sine(2000.0)[:, None])["centroid_hz"] == pytest.approx(
        2000.0, rel=0.02
    )


@pytest.mark.parametrize("rot_hz", [12.0, 33.3, 61.0])
def test_rotation_speed_from_tachometer_pulses(rot_hz):
    f = features.speed_features(_tach(rot_hz)[:, None])
    assert f["rotation_hz"] == pytest.approx(rot_hz, rel=0.005)


def test_flat_tachometer_gives_nan_speed():
    f = features.speed_features(np.zeros((N, 1), dtype=np.float32))
    assert np.isnan(f["rotation_hz"])


# --- whole-window behaviour --------------------------------------------------------------------


def test_feature_names_match_extracted_keys_and_order():
    out = features.extract_window(_window())
    assert list(out) == features.feature_names()


def test_feature_names_are_prefixed_by_their_modality():
    for name in features.feature_names():
        assert name.split(".")[0] in config.MODALITIES


@pytest.mark.parametrize("changed", list(config.MODALITIES))
def test_changing_one_modality_leaves_the_others_unchanged(changed):
    base = _window(seed=1)
    other = base.copy()
    for col in config.MODALITIES[changed]:
        other[:, config.COLUMNS.index(col)] = np.random.default_rng(9).normal(size=N) * 5
    a, b = features.extract_window(base), features.extract_window(other)
    for name in features.feature_names():
        if not name.startswith(changed + "."):
            assert a[name] == b[name], name


def test_extract_window_rejects_wrong_shape():
    with pytest.raises(ValueError, match="channels"):
        features.extract_window(np.zeros((N, 3), dtype=np.float32))
