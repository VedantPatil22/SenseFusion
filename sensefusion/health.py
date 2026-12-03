"""Sensor health checks: OK / Degraded / Missing, with reasons and a quality score.

Thresholds are learned from clean windows of the train and tuning recordings of **all four
conditions** (guide 3.4), so that a real machine fault is less likely to be mistaken for a bad
sensor. The monitor is never told which failure was injected; it sees only the signal.

Checks per window and modality:
  connected       data arrived at all
  complete        no lost samples (more than half lost counts as Missing)
  not_flat        every channel still moves (catches Stuck)
  level_in_range  every channel's AC level within the learned range
  noise_in_range  every channel's roughness (sample-to-sample change vs level) within range
  not_clipped     no channel saturates at its extremes more than clean data does
  typical         the modality's features are not far from clean reference data
  not_repeated    the window is not an exact copy of one already seen (SECURITY_REVIEW S2)

The repeat memory must be cleared when the recording changes or the replay loops back to its start
(`reset_fingerprints`), because the demo loops recordings on purpose.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from sensefusion import config, features
from sensefusion.types import HealthReport, ObservedFeatures, SensorStatus

_EPS = 1e-9
MISSING_FRACTION = 0.5  # more than this share of samples lost -> Missing rather than Degraded
MAX_FINGERPRINTS = 64  # remembered windows per sensor (about a minute of replay)
Z_CLIP = 50.0  # cap on robust z-scores so one wild feature cannot dominate the distance


def channel_stats(signal: np.ndarray) -> dict[str, np.ndarray]:
    """Per-channel raw statistics of a finite signal (samples x channels)."""
    x = np.asarray(signal, dtype=np.float64)
    ac = x - x.mean(axis=0)
    rms = np.sqrt(np.mean(ac**2, axis=0))
    rough = np.std(np.diff(x, axis=0), axis=0) / (rms + _EPS)
    span = x.max(axis=0) - x.min(axis=0)
    tol = 1e-3 * span
    clip = np.mean(x >= x.max(axis=0) - tol, axis=0) + np.mean(x <= x.min(axis=0) + tol, axis=0)
    return {"rms": rms, "rough": rough, "clip": clip}


@dataclass
class _ModalityReference:
    rms_lo: np.ndarray
    rms_hi: np.ndarray
    flat: np.ndarray
    rough_hi: np.ndarray
    clip_hi: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    distances: np.ndarray  # sorted distances of the reference windows
    threshold: float


@dataclass
class HealthReference:
    """Thresholds learned from clean reference windows."""

    modalities: dict[str, _ModalityReference]
    n_windows: int
    fitted_on: frozenset[str] = field(default_factory=frozenset)


def _distance(values: np.ndarray, ref_center: np.ndarray, ref_scale: np.ndarray) -> np.ndarray:
    z = np.clip((values - ref_center) / ref_scale, -Z_CLIP, Z_CLIP)
    return np.sqrt(np.mean(z**2, axis=-1))


def _columns(modality: str) -> list[int]:
    return [config.COLUMNS.index(c) for c in config.MODALITIES[modality]]


def fit_reference(windows: Iterable[np.ndarray], paths: Sequence[str] = ()) -> HealthReference:
    """Learn thresholds from clean full windows (samples x 8 channels)."""
    stats: dict[str, dict[str, list[np.ndarray]]] = {m: {} for m in config.MODALITIES}
    feats: dict[str, list[list[float]]] = {m: [] for m in config.MODALITIES}
    n = 0
    for window in windows:
        n += 1
        for m in config.MODALITIES:
            sig = window[:, _columns(m)]
            for key, value in channel_stats(sig).items():
                stats[m].setdefault(key, []).append(value)
            feats[m].append(list(features.extract(m, sig).values()))
    if n == 0:
        raise ValueError("no reference windows")

    refs = {}
    for m in config.MODALITIES:
        rms = np.array(stats[m]["rms"])
        rough = np.array(stats[m]["rough"])
        clip = np.array(stats[m]["clip"])
        f = np.array(feats[m], dtype=float)
        center = np.median(f, axis=0)
        mad = np.median(np.abs(f - center), axis=0) * 1.4826
        scale = np.maximum(mad, 1e-6 * (np.abs(center) + 1.0))
        dist = np.sort(_distance(f, center, scale))
        refs[m] = _ModalityReference(
            rms_lo=0.25 * np.quantile(rms, 0.005, axis=0),
            rms_hi=2.0 * np.quantile(rms, 0.995, axis=0),
            flat=0.05 * rms.min(axis=0),
            rough_hi=1.25 * np.quantile(rough, 0.995, axis=0),
            clip_hi=np.maximum(2.0 * np.quantile(clip, 0.995, axis=0), 0.005),
            center=center,
            scale=scale,
            distances=dist,
            threshold=1.1 * float(np.quantile(dist, 0.995)),
        )
    return HealthReference(modalities=refs, n_windows=n, fitted_on=frozenset(paths))


class HealthMonitor:
    """Stateful per session: remembers window fingerprints to catch replayed data."""

    def __init__(self, reference: HealthReference):
        self.reference = reference
        self._seen: dict[str, OrderedDict[bytes, None]] = {
            m: OrderedDict() for m in config.MODALITIES
        }

    def reset_fingerprints(self) -> None:
        for seen in self._seen.values():
            seen.clear()

    def _remember(self, modality: str, signal: np.ndarray) -> bool:
        """Record this window's fingerprint; True if it was already seen. Keeps only the most
        recent MAX_FINGERPRINTS per sensor (SECURITY_REVIEW S26)."""
        fingerprint = hashlib.blake2b(
            np.ascontiguousarray(signal).tobytes(), digest_size=16
        ).digest()
        seen = self._seen[modality]
        repeated = fingerprint in seen
        seen[fingerprint] = None
        seen.move_to_end(fingerprint)
        while len(seen) > MAX_FINGERPRINTS:
            seen.popitem(last=False)
        return repeated

    def check(
        self, modality: str, signal: np.ndarray | None
    ) -> tuple[HealthReport, ObservedFeatures | None]:
        """Health of one modality's window, and its features only if the sensor is OK."""
        if signal is None:
            return HealthReport(modality, SensorStatus.MISSING, {"connected": False}, 0.0), None

        checks: dict[str, bool] = {"connected": True}
        lost = float(np.mean(~np.isfinite(signal)))
        checks["complete"] = lost == 0.0
        if lost > MISSING_FRACTION:
            return HealthReport(modality, SensorStatus.MISSING, checks, 0.0), None
        if lost > 0.0:
            return HealthReport(modality, SensorStatus.DEGRADED, checks, 0.0), None

        ref = self.reference.modalities[modality]
        st = channel_stats(signal)
        checks["not_flat"] = bool(np.all(st["rms"] >= ref.flat))
        checks["level_in_range"] = bool(
            np.all((st["rms"] >= ref.rms_lo) & (st["rms"] <= ref.rms_hi))
        )
        checks["noise_in_range"] = bool(np.all(st["rough"] <= ref.rough_hi))
        checks["not_clipped"] = bool(np.all(st["clip"] <= ref.clip_hi))

        quality = 0.0
        observed = None
        if checks["not_flat"]:
            values = features.extract(modality, signal)
            vec = np.array(list(values.values()), dtype=float)
            if np.all(np.isfinite(vec)):
                d = float(_distance(vec, ref.center, ref.scale))
                checks["typical"] = d <= ref.threshold
                at_least_as_far = len(ref.distances) - np.searchsorted(ref.distances, d)
                quality = float(at_least_as_far / len(ref.distances))
                observed = ObservedFeatures(modality, values)
            else:
                checks["typical"] = False
        else:
            checks["typical"] = False

        checks["not_repeated"] = not self._remember(modality, signal)

        status = SensorStatus.OK if all(checks.values()) else SensorStatus.DEGRADED
        return HealthReport(modality, status, checks, quality), (
            observed if status is SensorStatus.OK else None
        )
