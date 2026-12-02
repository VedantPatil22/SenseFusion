"""Unit tests for the feature-table cache: it must never serve stale splits or stale features."""

import pandas as pd

from sensefusion import dataset, features

META = ["path", "class", "severity", "speed_hz", "window"]


def _fake_table(paths=("a.csv", "b.csv")) -> pd.DataFrame:
    rows = []
    for p in paths:
        for w in range(2):
            rows.append(
                {"path": p, "class": "normal", "severity": "none", "speed_hz": 30.0, "window": w}
                | dict.fromkeys(features.feature_names(), 1.0)
            )
    return pd.DataFrame(rows)


def test_attach_splits_uses_the_current_split_file():
    table = _fake_table()
    splits = pd.DataFrame(
        {
            "class": "normal",
            "severity": "none",
            "path": ["a.csv", "b.csv"],
            "split": ["test", "train"],
        }
    )
    out = dataset.attach_splits(table, splits)
    assert list(out.loc[out["path"] == "a.csv", "split"].unique()) == ["test"]
    assert list(out.columns) == dataset.META_COLUMNS + features.feature_names()
    assert len(out) == len(table)


def test_cache_is_reused_only_with_matching_fingerprint(tmp_path, monkeypatch):
    calls = []

    def fake_build(*args, **kwargs):
        calls.append(1)
        return _fake_table()

    monkeypatch.setattr(dataset, "_build_window_features", fake_build)
    splits = pd.DataFrame(
        {
            "class": "normal",
            "severity": "none",
            "path": ["a.csv", "b.csv"],
            "split": ["test", "train"],
        }
    )
    cache = tmp_path / "features.parquet"

    dataset.load_feature_table(cache=cache, splits=splits)
    dataset.load_feature_table(cache=cache, splits=splits)
    assert len(calls) == 1  # second call served from cache

    monkeypatch.setattr(dataset, "code_fingerprint", lambda: "changed")
    dataset.load_feature_table(cache=cache, splits=splits)
    assert len(calls) == 2  # code changed -> rebuilt
