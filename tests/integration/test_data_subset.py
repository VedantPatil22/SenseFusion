"""Integration tests: the extracted subset matches the committed file list and the config."""

import csv
from collections import Counter

import pytest

from sensefusion import config


def _committed_subset() -> list[dict[str, str]]:
    with config.SUBSET_LIST.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_committed_subset_list_is_balanced():
    counts = Counter(row["class"] for row in _committed_subset())
    assert set(counts) == set(config.CLASSES)
    assert min(counts.values()) >= sum(config.SPLIT_COUNTS.values())


@pytest.mark.usefixtures("require_data")
def test_every_listed_recording_exists_with_expected_size():
    for row in _committed_subset():
        path = config.DATA_DIR / row["path"]
        assert path.is_file(), f"missing {row['path']}"
        assert path.stat().st_size == int(row["bytes"]), f"size mismatch {row['path']}"


@pytest.mark.usefixtures("require_data")
def test_sample_recording_has_expected_shape():
    sample = config.DATA_DIR / _committed_subset()[0]["path"]
    with sample.open() as f:
        first = f.readline().strip().split(",")
        rows = 1 + sum(1 for _ in f)
    assert len(first) == len(config.COLUMNS)
    assert rows == config.RECORDING_SAMPLES
