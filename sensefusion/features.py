"""Per-modality summary features.

Rule (guide 3.2): each modality's features are computed from **its own channels only**, so a failed
sensor never removes another modality's features. `extract_window` enforces this by slicing columns
per modality before calling the modality's function.

Feature names are `<modality>.<channel>.<feature>` for vibration, `<modality>.<feature>` otherwise.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats

from sensefusion import config

FS = config.SAMPLE_RATE_HZ
# Fixed frequency bands (Hz). Upper edge is Nyquist (25.6 kHz).
BANDS = ((0, 200), (200, 1000), (1000, 5000), (5000, FS // 2))
# Dominant-frequency search range: covers 1x-10x running speed (12-62 Hz) without DC or resonances.
DOMINANT_RANGE_HZ = (5.0, 1000.0)
_EPS = 1e-12

CHANNEL_FEATURES = (
    "rms",
    "p2p",
    "kurtosis",
    "crest",
    *(f"band_{lo}_{hi}" for lo, hi in BANDS),
    "dominant_hz",
)
SOUND_FEATURES = (
    "rms",
    "zcr_hz",
    "centroid_hz",
    *(f"band_{lo}_{hi}" for lo, hi in BANDS),
    "dominant_hz",
)
SPEED_FEATURES = ("rotation_hz",)


def _power_spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One-sided power spectrum of a mean-removed, Hann-windowed signal."""
    x = x - x.mean()
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1.0 / FS)
    return freqs, spec


def _band_log_powers(freqs: np.ndarray, spec: np.ndarray) -> dict[str, float]:
    """log10 of each band's share of total power (0 = all power in that band)."""
    total = spec[1:].sum() + _EPS
    out = {}
    for lo, hi in BANDS:
        mask = (freqs >= lo) & (freqs < hi) if hi < FS // 2 else freqs >= lo
        mask[0] = False  # ignore DC
        out[f"band_{lo}_{hi}"] = float(np.log10(spec[mask].sum() / total + _EPS))
    return out


def _dominant_hz(freqs: np.ndarray, spec: np.ndarray) -> float:
    lo, hi = DOMINANT_RANGE_HZ
    mask = (freqs >= lo) & (freqs <= hi)
    if spec[mask].max() <= _EPS:
        return 0.0
    return float(freqs[mask][np.argmax(spec[mask])])


def channel_features(x: np.ndarray) -> dict[str, float]:
    """Time and frequency features of one vibration channel (DC offset removed)."""
    x = np.asarray(x, dtype=np.float64)
    ac = x - x.mean()
    rms = float(np.sqrt(np.mean(ac**2)))
    peak = float(np.max(np.abs(ac)))
    freqs, spec = _power_spectrum(x)
    return {
        "rms": rms,
        "p2p": float(x.max() - x.min()),
        "kurtosis": float(stats.kurtosis(ac, fisher=False)) if rms > _EPS else 0.0,
        "crest": peak / rms if rms > _EPS else 0.0,
        **_band_log_powers(freqs, spec),
        "dominant_hz": _dominant_hz(freqs, spec),
    }


def vibration_features(signals: np.ndarray) -> dict[str, float]:
    """Per-channel features for the six accelerometer channels (samples x 6)."""
    out = {}
    for i, name in enumerate(config.MODALITIES["vibration"]):
        for key, value in channel_features(signals[:, i]).items():
            out[f"{name}.{key}"] = value
    return out


def sound_features(signals: np.ndarray) -> dict[str, float]:
    """Microphone features (samples x 1)."""
    x = np.asarray(signals[:, 0], dtype=np.float64)
    ac = x - x.mean()
    rms = float(np.sqrt(np.mean(ac**2)))
    signs = np.signbit(ac)
    crossings = np.count_nonzero(signs[1:] != signs[:-1])
    freqs, spec = _power_spectrum(x)
    power = spec[1:].sum()
    centroid = float((freqs[1:] * spec[1:]).sum() / power) if power > _EPS else 0.0
    return {
        "rms": rms,
        "zcr_hz": crossings / (len(x) / FS),
        "centroid_hz": centroid,
        **_band_log_powers(freqs, spec),
        "dominant_hz": _dominant_hz(freqs, spec),
    }


def speed_features(signals: np.ndarray) -> dict[str, float]:
    """Rotation frequency from tachometer pulses (samples x 1).

    Rising edges are found at the midpoint between the signal's minimum and maximum; speed is the
    sampling rate divided by the mean edge spacing. Returns NaN when fewer than two clean edges
    exist (flat or disconnected tachometer); the health checks treat that as missing.
    """
    x = np.asarray(signals[:, 0], dtype=np.float64)
    lo, hi = x.min(), x.max()
    if hi - lo < 0.5:  # tachometer swings ~6 V; less than 0.5 V means no pulses
        return {"rotation_hz": float("nan")}
    above = x > (lo + hi) / 2
    edges = np.flatnonzero(~above[:-1] & above[1:])
    if len(edges) < 2:
        return {"rotation_hz": float("nan")}
    period_samples = np.mean(np.diff(edges)) * config.TACHOMETER_PULSES_PER_REV
    return {"rotation_hz": float(FS / period_samples)}


EXTRACTORS: dict[str, tuple[Callable[[np.ndarray], dict[str, float]], list[str]]] = {
    "vibration": (
        vibration_features,
        [f"{ch}.{f}" for ch in config.MODALITIES["vibration"] for f in CHANNEL_FEATURES],
    ),
    "sound": (sound_features, list(SOUND_FEATURES)),
    "speed": (speed_features, list(SPEED_FEATURES)),
}


def feature_names(modalities: tuple[str, ...] | None = None) -> list[str]:
    """Full feature names in a fixed order, optionally for a subset of modalities."""
    mods = modalities or tuple(config.MODALITIES)
    return [f"{m}.{name}" for m in config.MODALITIES if m in mods for name in EXTRACTORS[m][1]]


def extract(modality: str, signals: np.ndarray) -> dict[str, float]:
    """Features of one modality from its own channels only (samples x that modality's channels)."""
    func, names = EXTRACTORS[modality]
    values = func(signals)
    return {f"{modality}.{name}": values[name] for name in names}


def extract_window(window: np.ndarray) -> dict[str, float]:
    """All features of one window (samples x 8 channels), in `feature_names()` order."""
    if window.ndim != 2 or window.shape[1] != len(config.COLUMNS):
        raise ValueError(
            f"window must be samples x {len(config.COLUMNS)} channels, got {window.shape}"
        )
    out: dict[str, float] = {}
    for modality, columns in config.MODALITIES.items():
        idx = [config.COLUMNS.index(c) for c in columns]
        out.update(extract(modality, window[:, idx]))
    return out
