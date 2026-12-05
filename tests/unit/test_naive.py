"""The 'simpler system' shown for comparison: fill lost sensors with training averages and keep
using the three-sensor model, the same baseline Proof & Limits measures."""

import pandas as pd
import pytest

from sensefusion import config, features, models, naive
from tests.unit.test_models import FAST, _table


@pytest.fixture(scope="module")
def setup():
    table = _table()
    full = tuple(config.MODALITIES)
    clf = models.FaultClassifier(full, params=FAST).fit(table)
    means = naive.train_means(table)
    return clf, means, table


def test_training_means_come_from_train_rows_only(setup):
    _, means, table = setup
    col = features.feature_names(("speed",))[0]
    assert means[col] == pytest.approx(table[table["split"] == "train"][col].mean())


def test_lost_sensors_are_filled_with_averages_and_working_ones_kept(setup):
    _, means, table = setup
    row = table.iloc[0]
    observed = {m: {f: float(row[f]) for f in features.feature_names((m,))} for m in ("sound",)}
    filled = naive.filled_row(observed, means)
    for f in features.feature_names(("sound",)):
        assert filled[f].iloc[0] == pytest.approx(row[f])
    for f in features.feature_names(("vibration", "speed")):
        assert filled[f].iloc[0] == pytest.approx(means[f])


def test_the_simpler_system_always_gives_one_confident_answer(setup):
    clf, means, table = setup
    row = table.iloc[0]
    observed = {"sound": {f: float(row[f]) for f in features.feature_names(("sound",))}}
    answer = naive.answer(clf, observed, means)
    assert answer.condition in config.CLASSES
    assert 0.0 <= answer.score <= 1.0
    # Even with nothing observed it still names a condition: that is the point of the contrast.
    assert naive.answer(clf, {}, means).condition in config.CLASSES


def test_filled_row_has_exactly_the_model_columns(setup):
    _, means, _ = setup
    assert list(naive.filled_row({}, means).columns) == features.feature_names()
    assert isinstance(naive.filled_row({}, means), pd.DataFrame)
