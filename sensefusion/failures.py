"""Failure injector: simulates sensor faults on a **copy** of one modality's signal.

The injector is part of the demo's simulation, not of the system. Health checks and inference are
never told which failure was injected (see `health.HealthMonitor.check`'s signature).

Failure kinds (guide 3.3) plus REPLAY, which replays an earlier healthy window. REPLAY exists to
test the replay-spoofing check (SECURITY_REVIEW S2).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

PACKET_SAMPLES = 1024  # one simulated network packet (about 20 ms at 51.2 kHz)


class FailureKind(StrEnum):
    NONE = "none"
    DISCONNECT = "disconnect"
    NOISE = "noise"
    STUCK = "stuck"
    PACKET_LOSS = "packet_loss"
    REPLAY = "replay"


@dataclass(frozen=True)
class Failure:
    """`level`: NOISE = noise std as a multiple of the signal's own std (0.3 mild, 2 strong);
    PACKET_LOSS = fraction of packets lost (0-1). Ignored by the other kinds."""

    kind: FailureKind = FailureKind.NONE
    level: float = 1.0


def inject(
    signal: np.ndarray,
    failure: Failure,
    rng: np.random.Generator,
    previous: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return the signal as the failed sensor would deliver it, or None when it sends nothing.

    `signal` is samples x channels for one modality and is never modified. `previous` is an
    earlier window of the same sensor, needed only for REPLAY.
    """
    kind = failure.kind
    if kind is FailureKind.DISCONNECT:
        return None
    if kind is FailureKind.REPLAY:
        if previous is None:
            raise ValueError("replay needs an earlier window of the same sensor")
        return previous.copy()

    out = np.array(signal, dtype=np.float32, copy=True)
    if kind is FailureKind.NONE:
        return out
    if kind is FailureKind.NOISE:
        spread = out.std(axis=0, keepdims=True)
        return out + rng.normal(0.0, 1.0, out.shape).astype(np.float32) * failure.level * spread
    if kind is FailureKind.STUCK:
        return np.repeat(out[:1], len(out), axis=0)
    if kind is FailureKind.PACKET_LOSS:
        if not 0.0 <= failure.level <= 1.0:
            raise ValueError(f"packet loss level must be a fraction 0-1, got {failure.level}")
        n_packets = int(np.ceil(len(out) / PACKET_SAMPLES))
        lost = rng.choice(n_packets, size=round(failure.level * n_packets), replace=False)
        for p in lost:
            out[p * PACKET_SAMPLES : (p + 1) * PACKET_SAMPLES] = np.nan
        return out
    raise ValueError(f"unknown failure kind {kind!r}")
