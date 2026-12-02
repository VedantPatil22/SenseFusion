"""Recording loading and validation, whole-recording splits, and windowing.

Every recording is treated as untrusted input: shape and values are validated before use.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from sensefusion import config

SPLIT_ORDER = ("test", "calibration", "tuning", "train")  # smallest, most important sets first
SPLIT_COLUMNS = ["class", "severity", "path", "split"]


class RecordingError(ValueError):
    """A recording file is missing or does not have the expected format."""


# --- subset and splits -------------------------------------------------------------------------


def load_subset(path: Path = config.SUBSET_LIST) -> pd.DataFrame:
    """The committed list of recordings used: class, severity, speed_hz, path, bytes."""
    return pd.read_csv(path, dtype={"class": str, "severity": str, "path": str})


def make_splits(
    subset: pd.DataFrame,
    counts: Mapping[str, int] = config.SPLIT_COUNTS,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Assign whole recordings to splits, per class, spread across speed and severity.

    Within a class, recordings are sorted by speed and cut into B consecutive speed bins, where B
    is the size of the largest non-train split. Each non-train split (test, calibration, tuning,
    in that order) takes one recording from each of `count` evenly spaced bins. Inside a bin it
    prefers the severity it has used least so far; remaining ties use the seeded generator.
    Everything left goes to train. So every small split covers the speed range and the severities.
    """
    needed = sum(counts.values())
    small = [name for name in SPLIT_ORDER if name != "train"]
    n_bins = max(counts[name] for name in small)
    rng = np.random.default_rng(seed)
    parts = []
    for cls in sorted(subset["class"].unique()):
        group = subset[subset["class"] == cls].sort_values(["speed_hz", "path"])
        if len(group) < needed:
            raise ValueError(f"class {cls!r} has {len(group)} recordings, needs {needed}")
        severity = dict(zip(group["path"], group["severity"], strict=True))
        bins = [list(b) for b in np.array_split(group["path"].to_numpy(), n_bins)]
        assigned: dict[str, str] = {}
        for name in small:
            used: Counter[str] = Counter()
            for b in np.unique(np.linspace(0, n_bins - 1, counts[name]).round().astype(int)):
                free = [p for p in bins[b] if p not in assigned]
                least = min(used[severity[p]] for p in free)
                choices = [p for p in free if used[severity[p]] == least]
                pick = choices[rng.integers(len(choices))]
                assigned[pick] = name
                used[severity[pick]] += 1
        part = group[["class", "severity", "path"]].copy()
        part["split"] = part["path"].map(assigned).fillna("train")
        parts.append(part[SPLIT_COLUMNS])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["class", "severity", "path"], ignore_index=True)


def save_splits(splits: pd.DataFrame, path: Path = config.SPLITS_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    splits[SPLIT_COLUMNS].to_csv(path, index=False, lineterminator="\n")


def load_splits(path: Path = config.SPLITS_FILE) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)[SPLIT_COLUMNS]


# --- recordings and windows --------------------------------------------------------------------


def load_recording(path: Path, expected_samples: int = config.RECORDING_SAMPLES) -> np.ndarray:
    """Load one CSV as float32 (samples x channels), validating shape and values."""
    path = Path(path)
    if not path.is_file():
        raise RecordingError(f"recording not found: {path}")
    try:
        frame = pd.read_csv(path, header=None, engine="pyarrow")
    except Exception as exc:  # parser errors vary by engine; report them uniformly
        raise RecordingError(f"cannot parse {path.name}: {exc}") from exc
    if frame.shape[1] != len(config.COLUMNS):
        raise RecordingError(
            f"{path.name}: {frame.shape[1]} columns, expected {len(config.COLUMNS)}"
        )
    if frame.shape[0] != expected_samples:
        raise RecordingError(f"{path.name}: {frame.shape[0]} samples, expected {expected_samples}")
    array = frame.to_numpy(dtype=np.float32)
    if not np.isfinite(array).all():
        raise RecordingError(f"{path.name}: contains non-finite values (NaN or infinity)")
    return array


def windows(recording: np.ndarray, window_samples: int = config.WINDOW_SAMPLES) -> np.ndarray:
    """Cut a recording into non-overlapping windows: (n_windows, window_samples, channels).

    An incomplete tail is dropped. Returns a view where possible, so callers must copy before
    modifying (the failure injector always works on a copy).
    """
    n = recording.shape[0] // window_samples
    return recording[: n * window_samples].reshape(n, window_samples, recording.shape[1])
