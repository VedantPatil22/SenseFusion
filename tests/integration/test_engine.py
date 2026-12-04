"""Integration tests: the full engine on real recordings with injected failures."""

import itertools

import numpy as np
import pytest

from sensefusion import config, data, engine, models, recovery
from sensefusion.failures import Failure, FailureKind, inject
from sensefusion.types import InferredFeatures, ObservedFeatures, Provenance

pytestmark = pytest.mark.usefixtures("require_data")
RNG = np.random.default_rng(0)


@pytest.fixture(scope="module")
def eng() -> engine.Engine:
    try:
        return engine.Engine.load()
    except FileNotFoundError:
        pytest.skip("artifacts not built yet (run: python -m sensefusion.train)")


@pytest.fixture(scope="module")
def windows() -> list[np.ndarray]:
    splits = data.load_splits()
    path = splits[(splits["split"] == "tuning") & (splits["class"] == "imbalance")]["path"].iloc[0]
    return list(data.windows(data.load_recording(config.DATA_DIR / path)))


def _split(window: np.ndarray) -> dict[str, np.ndarray]:
    return {
        m: window[:, [config.COLUMNS.index(c) for c in cols]].copy()
        for m, cols in config.MODALITIES.items()
    }


def _replay(eng, windows, n, failures=None):
    """Feed n windows, looping the recording like the demo does."""
    results = []
    for i, w in zip(range(n), itertools.cycle(range(len(windows))), strict=False):
        if w == 0 and i > 0:
            eng.new_recording()  # loop back to the start: clear repeat memory
        signals = _split(windows[w])
        for m, f in (failures or {}).items():
            if f is not None:
                signals[m] = inject(signals[m], f, RNG)
        results.append(eng.step(signals))
    return results


def test_all_sensors_healthy_uses_the_three_sensor_model(eng, windows):
    eng.reset()
    res = _replay(eng, windows, 7)  # crosses a loop boundary without repeat false alarms
    for r in res:
        assert r.usable == tuple(config.MODALITIES)
        assert r.active_model == "vibration+sound+speed"
        assert r.inferred == {}
        assert all(isinstance(o, ObservedFeatures) for o in r.observed.values())
        assert r.timing_ms > 0


def test_disconnected_vibration_is_inferred_and_model_switches(eng, windows):
    eng.reset()
    r = _replay(eng, windows, 2, {"vibration": Failure(FailureKind.DISCONNECT)})[-1]
    assert "vibration" not in r.usable
    assert r.active_model == "sound+speed"
    est = r.inferred["vibration"]
    assert isinstance(est, InferredFeatures) and est.provenance is Provenance.INFERRED
    assert est.sources == ("sound", "speed")
    known = [f for f in est.values if f not in est.unknown_features]
    assert known and all(est.lower[f] <= est.values[f] <= est.upper[f] for f in known)
    assert "vibration" not in r.observed


def test_ranges_of_non_negative_features_never_go_below_zero(eng, windows):
    eng.reset()
    r = _replay(eng, windows, 2, {"vibration": Failure(FailureKind.DISCONNECT)})[-1]
    est = r.inferred["vibration"]
    for f, lo in est.lower.items():
        if engine.is_non_negative(f):
            assert lo >= 0.0, f
    assert engine.is_non_negative("vibration.underhang_radial.rms")
    assert not engine.is_non_negative("vibration.underhang_radial.band_0_200")


def test_replay_history_keeps_inferred_ranges_for_the_trend_chart(eng):
    from sensefusion import replay

    eng.reset()
    session = replay.ReplaySession(eng, replay.demo_recordings(data.load_splits())[:1])
    session.set_failure("speed", Failure(FailureKind.DISCONNECT))
    session.advance()
    entry = session.history[-1]
    assert "speed" in entry["inferred"]
    assert set(entry["inferred_lower"]["speed"]) == set(entry["inferred"]["speed"])
    assert "speed" not in entry["observed"]


def test_history_fills_in_when_no_other_sensor_is_left(eng, windows):
    eng.reset()
    eng.step(_split(windows[0]))  # one healthy window: history now holds all three sensors
    r = eng.step({m: None for m in config.MODALITIES})
    assert r.decision.outcome == "Cannot determine"  # estimates are never evidence
    for m in config.MODALITIES:
        est = r.inferred[m]
        assert est.estimator == "history" and est.sources == ()
        assert est.history_age_s == pytest.approx(config.WINDOW_SECONDS)
        assert set(est.feature_estimator.values()) == {"history"}


def test_history_expires_after_the_calibrated_age(eng, windows):
    from sensefusion import uncertainty

    eng.reset()
    eng.step(_split(windows[0]))
    for _ in range(uncertainty.MAX_HISTORY_AGE + 1):
        r = eng.step({m: None for m in config.MODALITIES})
    assert r.inferred == {}  # too old to calibrate: no estimate rather than a stale one


def test_loop_keeps_history_but_new_recording_clears_it(eng, windows):
    eng.reset()
    eng.step(_split(windows[0]))
    eng.loop_restart()
    assert eng.step({m: None for m in config.MODALITIES}).inferred
    eng.reset()
    eng.step(_split(windows[0]))
    eng.new_recording()
    assert eng.step({m: None for m in config.MODALITIES}).inferred == {}


def test_estimator_is_chosen_per_feature_between_history_and_other_sensors(eng, windows):
    eng.reset()
    eng.step(_split(windows[0]))
    r = _replay(eng, windows[1:], 1, {"vibration": Failure(FailureKind.DISCONNECT)})[-1]
    est = r.inferred["vibration"]
    assert est.sources == ("sound", "speed")
    assert set(est.feature_estimator.values()) <= {"history", "cross-sensor"}
    assert est.estimator in {"history", "cross-sensor", "mixed"}
    known = [f for f in est.values if f in est.lower]
    assert known and all(est.lower[f] <= est.values[f] <= est.upper[f] for f in known)


def test_no_sensors_cannot_determine(eng, windows):
    eng.reset()
    off = {m: Failure(FailureKind.DISCONNECT) for m in config.MODALITIES}
    r = _replay(eng, windows, 1, off)[0]
    assert r.decision.outcome == "Cannot determine"
    assert r.usable == ()
    assert r.active_model is None


def test_restored_sensor_needs_three_clean_windows(eng, windows):
    eng.reset()
    _replay(eng, windows, 2, {"sound": Failure(FailureKind.DISCONNECT)})
    statuses = []
    for w in (2, 3, 4):
        r = eng.step(_split(windows[w]))
        statuses.append(r.status["sound"])
    assert statuses[:2] == ["Recovering 1/3", "Recovering 2/3"]
    assert statuses[2] == "OK"
    _, count = eng.tracker.trust(("sound", ("vibration", "speed")))
    assert count > 0  # real comparisons were made


def test_noisy_microphone_is_shown_degraded_not_recovering(eng, windows):
    # A sensor excluded for disagreeing with the others has not "returned"; it is degraded.
    eng.reset()
    eng.step(_split(windows[0]))
    statuses = []
    for w in (1, 2):
        signals = _split(windows[w])
        signals["sound"] = inject(signals["sound"], Failure(FailureKind.NOISE, 1.0), RNG)
        r = eng.step(signals)
        statuses.append(r.status["sound"])
        assert "sound" not in r.usable
        assert any("inconsistent" in x for x in r.reasons["sound"])
    assert statuses == ["Degraded", "Degraded"]


def test_faulty_returned_sensor_does_not_raise_trust(eng, windows):
    eng.reset()
    _replay(eng, windows, 2, {"sound": Failure(FailureKind.DISCONNECT)})
    key = ("sound", ("vibration", "speed"))
    before = eng.tracker.trust(key)
    signals = _split(windows[2])
    signals["sound"] = inject(signals["sound"], Failure(FailureKind.STUCK), RNG)
    r = eng.step(signals)
    assert r.status["sound"] != "OK"
    assert eng.tracker.trust(key) == before
    assert eng.tracker.progress("sound") == 0


def test_classifier_only_ever_receives_observed_features(eng, windows, monkeypatch):
    seen = []
    original = models.FaultClassifier.predict_proba_observed

    def spy(self, observed):
        seen.extend(type(v) for v in observed.values())
        return original(self, observed)

    monkeypatch.setattr(models.FaultClassifier, "predict_proba_observed", spy)
    eng.reset()
    _replay(eng, windows, 3, {"vibration": Failure(FailureKind.DISCONNECT)})
    assert seen and set(seen) == {ObservedFeatures}


def test_runtime_models_use_one_cpu_core_each(eng):
    # SECURITY_REVIEW S22: n_jobs=-1 per call would saturate a shared server
    forests = [c._model for c in eng.classifiers.values()]
    forests += [e._model for e in eng.estimators.values()]
    assert forests and all(f.n_jobs == 1 for f in forests)


def test_consistency_report_skips_the_calibration_window_and_counts_scenarios(eng):
    from sensefusion import evaluate

    splits = data.load_splits()
    one = splits[splits["split"] == "calibration"].head(1)
    rep = evaluate.consistency_report(eng, one, eng.calibration)
    assert rep["recordings"] == 1
    for scenario in rep["rates"].values():
        assert scenario["windows"] == config.WINDOWS_PER_RECORDING - 1  # one used for ranges


def test_recovery_constant_matches_engine(eng):
    assert recovery.REQUIRED_CLEAN == 3
