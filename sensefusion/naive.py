"""What a simpler system would say, shown next to SenseFusion's answer for comparison.

The simpler system is the "fill with averages" baseline that Proof & Limits measures: it keeps
using the three-sensor model and replaces any lost sensor's readings with their training-set
averages. It never refuses and never says a sensor is unreliable. Display only: nothing here
feeds SenseFusion's verdict, which uses only the sensors it trusts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from sensefusion import config, dataset, evaluate, features


@dataclass(frozen=True)
class Answer:
    condition: str
    score: float  # the model's score for that condition, 0 to 1


def train_means(table: pd.DataFrame) -> pd.Series:
    """Feature averages over the train split, as the measured baseline uses."""
    train = table[table["split"] == "train"]
    return train[dataset.feature_columns(train)].mean()


def filled_row(observed: Mapping[str, Mapping[str, float]], means: pd.Series) -> pd.DataFrame:
    """One row of every model feature: working sensors' readings, the rest filled by averages."""
    names = features.feature_names()
    row = pd.DataFrame([{n: float(means[n]) for n in names}], columns=names)
    for values in observed.values():
        for name, value in values.items():
            row[name] = float(value)
    lost = [m for m in config.MODALITIES if m not in observed]
    return evaluate.fill_missing(row, lost, "mean", train_means=means) if lost else row


def answer(
    full_classifier, observed: Mapping[str, Mapping[str, float]], means: pd.Series
) -> Answer:
    """The single condition the simpler system would report."""
    proba = full_classifier.predict_proba_table(filled_row(observed, means)).iloc[0]
    return Answer(str(proba.idxmax()), float(proba.max()))
