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


class SensorStatus(Enum):
    OK = "OK"
    DEGRADED = "Degraded"
    MISSING = "Missing"


@dataclass(frozen=True)
class HealthReport:
    """Result of one sensor's health checks for one window.

    `quality` is a quality score in 0-1 (share of clean reference windows at least as far from
    typical as this one). It is **not** a probability.
    """

    modality: str
    status: SensorStatus
    checks: Mapping[str, bool]
    quality: float


@dataclass(frozen=True)
class Decision:
    """What the technician sees first: outcome, evidence level and next action (guide 3.8)."""

    outcome: str  # "Likely imbalance" | "Likely imbalance, verify manually" | "Cannot determine"
    candidates: tuple[str, ...]
    evidence: str
    next_action: str
    suggested_sensor: str | None = None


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
    """Estimated features of a missing or degraded sensor. Display only, never evidence.

    Features the estimator cannot predict better than the training average are listed in
    `unknown_features` and have NaN values. `lower`/`upper` hold the conformal range once
    calibrated (Phase 4); until then they are empty.
    """

    modality: str
    values: Mapping[str, float]
    lower: Mapping[str, float]
    upper: Mapping[str, float]
    estimator: Literal["cross-sensor", "history"]
    sources: tuple[str, ...]
    history_age_s: float | None = None
    label: Literal["Estimate usable", "Verify manually", "Unknown"] = "Verify manually"
    unknown_features: tuple[str, ...] = ()
    provenance: Provenance = field(default=Provenance.INFERRED, init=False)
