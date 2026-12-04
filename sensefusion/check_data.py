"""Check that the MaFaulDa recordings this project uses are in data/, where the code expects them.

    python -m sensefusion.check_data

Download the four archives Normal, Imbalance, Horizontal Misalignment and Vertical Misalignment
from the official MaFaulDa page and extract them into data/, so that these paths exist:

    data/normal/12.288.csv
    data/imbalance/10g/13.9264.csv
    data/horizontal-misalignment/0.5mm/12.288.csv
    data/vertical-misalignment/0.51mm/12.4928.csv

When all 196 recordings listed in sensefusion/resources/data_subset.csv are present with their
original sizes, this writes data/subset_manifest.csv, the marker the integration tests look for.
Nothing is downloaded or changed apart from that marker.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from sensefusion import config, data

SOURCE = "https://www02.smt.ufrj.br/~offshore/mfs/page_01.html"
MARKER = "subset_manifest.csv"


@dataclass
class Report:
    present: int = 0
    missing: list[str] = field(default_factory=list)
    wrong_size: list[str] = field(default_factory=list)
    nested_in: str | None = None  # a sub-folder of data/ that holds the recordings instead

    @property
    def ok(self) -> bool:
        return not self.missing and not self.wrong_size


def check(data_dir: Path, subset: pd.DataFrame) -> Report:
    report = Report()
    for rel, size in zip(subset["path"], subset["bytes"], strict=True):
        f = data_dir / rel
        if not f.is_file():
            report.missing.append(rel)
        elif f.stat().st_size != int(size):
            report.wrong_size.append(rel)
        else:
            report.present += 1
    if report.missing and data_dir.is_dir():
        first = subset["path"].iloc[0]
        for sub in sorted(p for p in data_dir.iterdir() if p.is_dir()):
            if (sub / first).is_file():
                report.nested_in = sub.name
                break
    return report


def run(data_dir: Path = config.DATA_DIR, subset: pd.DataFrame | None = None) -> int:
    subset = data.load_subset() if subset is None else subset
    report = check(data_dir, subset)
    total = len(subset)
    print(f"{report.present} of {total} recordings found in {data_dir}")
    if report.ok:
        subset.to_csv(data_dir / MARKER, index=False)
        print(f"All present. Wrote {data_dir / MARKER}; integration tests will now run.")
        return 0
    if report.nested_in:
        print(
            f"The recordings are inside data/{report.nested_in}/. Move its folders up one level "
            f"so that data/{subset['path'].iloc[0]} exists."
        )
    if report.missing:
        print(f"{len(report.missing)} missing, for example: data/{report.missing[0]}")
    if report.wrong_size:
        print(
            f"{len(report.wrong_size)} have a different size from the original, for example: "
            f"data/{report.wrong_size[0]} (incomplete download or extraction?)"
        )
    print(f"Get the Normal, Imbalance and both Misalignment archives from {SOURCE}")
    return 1


if __name__ == "__main__":
    sys.exit(run())
