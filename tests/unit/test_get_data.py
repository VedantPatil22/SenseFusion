"""The fetcher takes only the recordings this project uses, from the official archives."""

import re
import zipfile

import pandas as pd
import pytest

from sensefusion import get_data

SUBSET = pd.DataFrame(
    {
        "class": ["normal", "imbalance"],
        "severity": ["none", "10g"],
        "speed_hz": [12.288, 13.9264],
        "path": ["normal/12.288.csv", "imbalance/10g/13.9264.csv"],
        "bytes": [11, 22],
    }
)


def _archives(tmp_path, sizes=None):
    """Fake official archives: each holds the needed recording plus one we do not use."""
    sizes = sizes or {"normal/12.288.csv": 11, "imbalance/10g/13.9264.csv": 22}
    paths = {}
    for cls in ("normal", "imbalance"):
        zpath = tmp_path / f"{cls}.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for rel, size in sizes.items():
                if rel.startswith(cls):
                    z.writestr(rel, b"1" * size)
            z.writestr(f"{cls}/unused.csv", b"9" * 50)
        paths[f"{cls}.zip"] = zpath
    return lambda name: open(paths[name], "rb")


def test_fetches_only_the_listed_recordings_and_writes_the_marker(tmp_path):
    data_dir = tmp_path / "data"
    get_data.fetch(data_dir, SUBSET, open_archive=_archives(tmp_path))
    assert (data_dir / "normal/12.288.csv").read_bytes() == b"1" * 11
    assert (data_dir / "imbalance/10g/13.9264.csv").stat().st_size == 22
    assert not (data_dir / "normal/unused.csv").exists()
    assert (data_dir / "subset_manifest.csv").exists()


def test_keeps_recordings_that_are_already_complete(tmp_path):
    data_dir = tmp_path / "data"
    (data_dir / "normal").mkdir(parents=True)
    (data_dir / "normal/12.288.csv").write_bytes(b"2" * 11)  # right size: left alone
    fetched = get_data.fetch(data_dir, SUBSET, open_archive=_archives(tmp_path))
    assert fetched == ["imbalance/10g/13.9264.csv"]
    assert (data_dir / "normal/12.288.csv").read_bytes() == b"2" * 11


def test_refuses_a_recording_whose_size_differs_from_the_list(tmp_path):
    bad = _archives(tmp_path, {"normal/12.288.csv": 10, "imbalance/10g/13.9264.csv": 22})
    with pytest.raises(get_data.FetchError, match=re.escape("normal/12.288.csv")):
        get_data.fetch(tmp_path / "data", SUBSET, open_archive=bad)
    assert not (tmp_path / "data" / "normal/12.288.csv").exists()


def test_archive_names_come_from_the_class_folder():
    assert get_data.archive_for("vertical-misalignment/0.51mm/12.4928.csv") == (
        "vertical-misalignment.zip"
    )
