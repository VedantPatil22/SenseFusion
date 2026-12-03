"""Unit tests for sensefusion.health. Reference windows are small signals built in the test."""

import inspect

import numpy as np
import pytest

from sensefusion import config, health
from sensefusion.failures import Failure, FailureKind, inject
from sensefusion.types import ObservedFeatures, SensorStatus

N = config.WINDOW_SAMPLES
T = np.arange(N) / config.SAMPLE_RATE_HZ
COL = {name: i for i, name in enumerate(config.COLUMNS)}


def _window(seed: int, rot_hz: float = 30.0) -> np.ndarray:
    """A plausible 8-channel window: tachometer pulses, tonal vibration plus noise, noisy mic."""
    rng = np.random.default_rng(seed)
    w = np.empty((N, len(config.COLUMNS)), dtype=np.float32)
    w[:, 0] = np.where((T * rot_hz) % 1.0 < 0.1, 5.0, 0.0)
    for i in range(1, 7):
        w[:, i] = np.sin(2 * np.pi * rot_hz * T + i) + rng.normal(0, 0.3, N)
    w[:, 7] = rng.normal(0, 0.2, N)
    return w


@pytest.fixture(scope="module")
def reference() -> health.HealthReference:
    rng = np.random.default_rng(5)
    windows = [_window(s, rot_hz=float(rng.uniform(15, 60))) for s in range(40)]
    return health.fit_reference(windows)


def _signal(window: np.ndarray, modality: str) -> np.ndarray:
    return window[:, [COL[c] for c in config.MODALITIES[modality]]]


@pytest.fixture
def monitor(reference) -> health.HealthMonitor:
    return health.HealthMonitor(reference)


def test_detector_is_never_told_which_failure_was_injected():
    params = list(inspect.signature(health.HealthMonitor.check).parameters)
    assert params == ["self", "modality", "signal"]


@pytest.mark.parametrize("modality", list(config.MODALITIES))
def test_clean_window_is_ok_and_returns_observed_features(monitor, modality):
    report, observed = monitor.check(modality, _signal(_window(100), modality))
    assert report.status is SensorStatus.OK, report.checks
    assert isinstance(observed, ObservedFeatures)
    assert observed.modality == modality
    assert 0.0 <= report.quality <= 1.0


def test_disconnected_sensor_is_missing_and_has_no_features(monitor):
    report, observed = monitor.check("sound", None)
    assert report.status is SensorStatus.MISSING
    assert observed is None


def test_mostly_lost_packets_count_as_missing(monitor):
    sig = inject(
        _signal(_window(101), "vibration"),
        Failure(FailureKind.PACKET_LOSS, 0.7),
        np.random.default_rng(0),
    )
    assert monitor.check("vibration", sig)[0].status is SensorStatus.MISSING


def test_some_lost_packets_degrade_the_sensor(monitor):
    sig = inject(
        _signal(_window(102), "vibration"),
        Failure(FailureKind.PACKET_LOSS, 0.1),
        np.random.default_rng(0),
    )
    report, observed = monitor.check("vibration", sig)
    assert report.status is SensorStatus.DEGRADED
    assert report.checks["complete"] is False
    assert observed is None  # degraded sensors are excluded from inference


@pytest.mark.parametrize("modality", list(config.MODALITIES))
def test_stuck_sensor_is_degraded(monitor, modality):
    sig = inject(
        _signal(_window(103), modality), Failure(FailureKind.STUCK), np.random.default_rng(0)
    )
    report, _ = monitor.check(modality, sig)
    assert report.status is SensorStatus.DEGRADED
    assert report.checks["not_flat"] is False


@pytest.mark.parametrize("modality", list(config.MODALITIES))
def test_strong_noise_is_degraded(monitor, modality):
    sig = inject(
        _signal(_window(104), modality), Failure(FailureKind.NOISE, 3.0), np.random.default_rng(0)
    )
    assert monitor.check(modality, sig)[0].status is SensorStatus.DEGRADED


def test_noise_lowers_the_quality_score(monitor):
    clean = _signal(_window(105), "vibration")
    noisy = inject(clean, Failure(FailureKind.NOISE, 3.0), np.random.default_rng(0))
    q_clean = monitor.check("vibration", clean)[0].quality
    monitor.reset_fingerprints()
    q_noisy = monitor.check("vibration", noisy)[0].quality
    assert q_noisy < q_clean


def test_replayed_window_is_degraded_until_fingerprints_reset(monitor):
    sig = _signal(_window(106), "vibration")
    assert monitor.check("vibration", sig)[0].status is SensorStatus.OK
    second = monitor.check("vibration", sig.copy())[0]
    assert second.status is SensorStatus.DEGRADED
    assert second.checks["not_repeated"] is False
    monitor.reset_fingerprints()  # e.g. the replay loops back to the start of the recording
    assert monitor.check("vibration", sig)[0].status is SensorStatus.OK


def test_repeat_memory_is_bounded(monitor):
    # SECURITY_REVIEW S26: the fingerprint memory must not grow without limit
    for seed in range(health.MAX_FINGERPRINTS + 10):
        sig = np.random.default_rng(seed).normal(size=(64, 1)).astype(np.float32)
        monitor._remember("sound", sig)
    assert len(monitor._seen["sound"]) == health.MAX_FINGERPRINTS


def test_reference_records_how_many_windows_it_was_fitted_on(reference):
    assert reference.n_windows == 40
