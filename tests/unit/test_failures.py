"""Unit tests for sensefusion.failures (the injector works on copies of small test signals)."""

import numpy as np
import pytest

from sensefusion.failures import PACKET_SAMPLES, Failure, FailureKind, inject

RNG = np.random.default_rng(0)


def _signal(n: int = 20_480, channels: int = 2) -> np.ndarray:
    return np.random.default_rng(1).normal(size=(n, channels)).astype(np.float32)


@pytest.mark.parametrize("kind", list(FailureKind))
def test_injector_never_modifies_its_input(kind):
    sig = _signal()
    before = sig.copy()
    prev = _signal() * 2 if kind is FailureKind.REPLAY else None
    inject(sig, Failure(kind, level=0.5), np.random.default_rng(0), previous=prev)
    np.testing.assert_array_equal(sig, before)


def test_none_returns_an_equal_copy():
    sig = _signal()
    out = inject(sig, Failure(FailureKind.NONE), RNG)
    np.testing.assert_array_equal(out, sig)
    assert out is not sig


def test_disconnect_returns_no_data():
    assert inject(_signal(), Failure(FailureKind.DISCONNECT), RNG) is None


def test_noise_level_is_relative_to_signal_spread():
    sig = _signal(100_000, 1)
    out = inject(sig, Failure(FailureKind.NOISE, level=2.0), np.random.default_rng(3))
    # independent noise with std = 2 x signal std  ->  total std = sqrt(1 + 2^2) x signal std
    assert out.std() / sig.std() == pytest.approx(np.sqrt(5), rel=0.02)


def test_stuck_holds_the_first_value_per_channel():
    sig = _signal()
    out = inject(sig, Failure(FailureKind.STUCK), RNG)
    np.testing.assert_array_equal(out, np.broadcast_to(sig[:1], sig.shape))


def test_packet_loss_blanks_whole_chunks_at_the_requested_rate():
    sig = _signal(PACKET_SAMPLES * 100)
    out = inject(sig, Failure(FailureKind.PACKET_LOSS, level=0.2), np.random.default_rng(4))
    lost = np.isnan(out[:, 0])
    assert lost.mean() == pytest.approx(0.2, abs=0.01)
    chunks = lost.reshape(100, PACKET_SAMPLES)
    assert set(chunks.mean(axis=1)) <= {0.0, 1.0}  # whole packets, never partial
    np.testing.assert_array_equal(np.isnan(out[:, 1]), lost)  # all channels share a packet


def test_replay_returns_a_copy_of_an_earlier_window():
    prev = _signal() * 3
    out = inject(_signal(), Failure(FailureKind.REPLAY), RNG, previous=prev)
    np.testing.assert_array_equal(out, prev)
    assert out is not prev


def test_replay_without_an_earlier_window_raises():
    with pytest.raises(ValueError, match="earlier window"):
        inject(_signal(), Failure(FailureKind.REPLAY), RNG)


@pytest.mark.parametrize("level", [-0.1, 1.5])
def test_packet_loss_level_must_be_a_fraction(level):
    with pytest.raises(ValueError, match="fraction"):
        inject(_signal(), Failure(FailureKind.PACKET_LOSS, level=level), RNG)
