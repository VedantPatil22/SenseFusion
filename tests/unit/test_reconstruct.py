"""Unit tests for sensefusion.reconstruct (cross-sensor estimators).

Feature tables are built in the test (never saved, never used for results).
"""

import numpy as np
import pandas as pd
import pytest

from sensefusion import config, features, reconstruct
from sensefusion.types import InferredFeatures, ObservedFeatures, Provenance

FAST = {"n_estimators": 30, "min_samples_leaf": 2}


def _table(split: str = "train", n_rec: int = 6, seed: int = 0) -> pd.DataFrame:
    """Vibration and sound features both follow a hidden 'state'; speed is pure noise."""
    rng = np.random.default_rng(seed)
    names = features.feature_names()
    rows = []
    for k, cls in enumerate(config.CLASSES):
        for r in range(n_rec):
            for w in range(config.WINDOWS_PER_RECORDING):
                state = k + rng.normal(0, 0.2)
                vals = {}
                for n in names:
                    if n.startswith("speed."):
                        vals[n] = rng.normal(30, 5)
                    else:
                        vals[n] = state + rng.normal(0, 0.1)
                rows.append(
                    {
                        "path": f"{cls}/{split}{r}.csv",
                        "class": cls,
                        "severity": "s",
                        "speed_hz": 30.0,
                        "split": split,
                        "window": w,
                    }
                    | vals
                )
    return pd.DataFrame(rows)


def _observed(row: pd.Series, modalities) -> dict[str, ObservedFeatures]:
    return {
        m: ObservedFeatures(m, {n: float(row[n]) for n in features.feature_names((m,))})
        for m in modalities
    }


def test_nine_target_and_source_pairs():
    pairs = reconstruct.estimator_keys()
    assert len(pairs) == 9
    for target, sources in pairs:
        assert sources and target not in sources


def test_sources_must_not_include_the_target():
    with pytest.raises(ValueError, match="target"):
        reconstruct.CrossSensorEstimator("sound", ("sound", "vibration"), params=FAST)


def test_fit_refuses_non_train_rows():
    est = reconstruct.CrossSensorEstimator("sound", ("vibration",), params=FAST)
    with pytest.raises(ValueError, match="train"):
        est.fit(pd.concat([_table(), _table("tuning", seed=1)]))


def test_estimate_is_labelled_inferred_with_its_sources():
    est = reconstruct.CrossSensorEstimator("sound", ("vibration",), params=FAST).fit(_table())
    est.assess(_table("tuning", seed=1))
    out = est.estimate(_observed(_table("tuning", seed=2).iloc[0], ("vibration",)))
    assert isinstance(out, InferredFeatures)
    assert out.provenance is Provenance.INFERRED
    assert out.modality == "sound"
    assert out.sources == ("vibration",)
    assert out.estimator == "cross-sensor"
    assert set(out.values) == set(features.feature_names(("sound",)))


def test_estimator_accepts_only_observed_inputs():
    est = reconstruct.CrossSensorEstimator("sound", ("vibration",), params=FAST).fit(_table())
    est.assess(_table("tuning", seed=1))
    names = features.feature_names(("vibration",))
    fake = InferredFeatures("vibration", dict.fromkeys(names, 0.0), {}, {}, "history", ())
    with pytest.raises(TypeError, match="observed"):
        est.estimate({"vibration": fake})


def test_learnable_features_beat_the_training_average():
    est = reconstruct.CrossSensorEstimator("sound", ("vibration",), params=FAST).fit(_table())
    skill = est.assess(_table("tuning", seed=1))
    assert all(s > 0.5 for s in skill.values())
    assert est.unknown_features == ()


def test_features_no_better_than_average_become_unknown():
    # speed is pure noise in this table, so it cannot be estimated from vibration
    est = reconstruct.CrossSensorEstimator("speed", ("vibration",), params=FAST).fit(_table())
    est.assess(_table("tuning", seed=1))
    assert est.unknown_features == ("speed.rotation_hz",)
    out = est.estimate(_observed(_table("tuning", seed=2).iloc[0], ("vibration",)))
    assert np.isnan(out.values["speed.rotation_hz"])
    assert out.label == "Unknown"


def test_estimate_requires_assessment_first():
    est = reconstruct.CrossSensorEstimator("sound", ("vibration",), params=FAST).fit(_table())
    with pytest.raises(RuntimeError, match="assess"):
        est.estimate(_observed(_table().iloc[0], ("vibration",)))


def test_assessment_refuses_train_and_test_rows():
    est = reconstruct.CrossSensorEstimator("sound", ("vibration",), params=FAST).fit(_table())
    with pytest.raises(ValueError, match="tuning"):
        est.assess(_table("test", seed=1))
