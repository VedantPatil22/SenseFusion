"""A judge who downloads MaFaulDa can check the files are where the code expects them."""

import pandas as pd

from sensefusion import check_data

SUBSET = pd.DataFrame(
    {
        "class": ["normal", "imbalance"],
        "severity": ["none", "6g"],
        "speed_hz": [12.288, 13.1072],
        "path": ["normal/12.288.csv", "imbalance/6g/13.1072.csv"],
        "bytes": [5, 7],
    }
)


def _write(root, rel, size):
    f = root / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"x" * size)


def test_reports_missing_recordings_and_writes_no_marker(tmp_path):
    _write(tmp_path, "normal/12.288.csv", 5)
    report = check_data.check(tmp_path, SUBSET)
    assert report.missing == ["imbalance/6g/13.1072.csv"]
    assert not report.ok
    assert check_data.run(tmp_path, SUBSET) == 1
    assert not (tmp_path / "subset_manifest.csv").exists()


def test_reports_files_whose_size_differs_from_the_original(tmp_path):
    _write(tmp_path, "normal/12.288.csv", 5)
    _write(tmp_path, "imbalance/6g/13.1072.csv", 3)
    report = check_data.check(tmp_path, SUBSET)
    assert report.wrong_size == ["imbalance/6g/13.1072.csv"]
    assert not report.ok


def test_complete_data_writes_the_marker_the_tests_look_for(tmp_path):
    _write(tmp_path, "normal/12.288.csv", 5)
    _write(tmp_path, "imbalance/6g/13.1072.csv", 7)
    assert check_data.run(tmp_path, SUBSET) == 0
    marker = pd.read_csv(tmp_path / "subset_manifest.csv")
    assert list(marker["path"]) == list(SUBSET["path"])


def test_finds_data_extracted_one_folder_too_deep(tmp_path):
    # A common mistake: the archive's own top folder ends up inside data/ (data/full/normal/...).
    _write(tmp_path / "full", "normal/12.288.csv", 5)
    report = check_data.check(tmp_path, SUBSET)
    assert report.nested_in == "full"
