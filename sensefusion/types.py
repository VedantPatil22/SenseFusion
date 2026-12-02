"""Provenance-carrying types shared by the pipeline.

The type of a feature bundle says where its values came from. The fault classifier accepts only
`ObservedFeatures`; `InferredFeatures` exist for display and can never be used as evidence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class Provenance(Enum):
    OBSERVED = "Observed"
    INFERRED = "Inferred"
    UNKNOWN = "Unknown"


@dataclass(frozen=True)
class ObservedFeatures:
    """Features computed from a sensor that passed its health checks.

    `values` is keyed by full feature names (for example "sound.rms"), as `features.extract`
    returns them.
    """

    modality: str
    values: Mapping[str, float]
    provenance: Provenance = field(default=Provenance.OBSERVED, init=False)


@dataclass(frozen=True)
class InferredFeatures:
    """Estimated features of a missing or degraded sensor. Display only, never evidence."""

    modality: str
    values: Mapping[str, float]
    lower: Mapping[str, float]
    upper: Mapping[str, float]
    estimator: Literal["cross-sensor", "history"]
    sources: tuple[str, ...]
    history_age_s: float | None = None
    label: Literal["Estimate usable", "Verify manually", "Unknown"] = "Verify manually"
    provenance: Provenance = field(default=Provenance.INFERRED, init=False)
