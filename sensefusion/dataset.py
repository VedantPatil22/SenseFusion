"""Window-level feature table built from the real recordings, with a Parquet cache.

The cache holds features only. The split column is attached from the committed split file every time
the table is loaded, so a changed split can never be served stale. The cache is also keyed to a
fingerprint of the code that computes features, so changed feature maths forces a rebuild.

Run `python -m sensefusion.dataset` to write the split file if missing and (re)build the cache.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import pandas as pd

from sensefusion import config, data, features

META_COLUMNS = ["path", "class", "severity", "speed_hz", "split", "window"]
_FINGERPRINT_SOURCES = ("config.py", "data.py", "features.py")


def feature_columns(table: pd.DataFrame) -> list[str]:
    """Only real feature columns (prefixed by a modality). Metadata such as class, split or the
    filename speed can never be selected, so it cannot leak into a model."""
    return [c for c in table.columns if c.split(".")[0] in config.MODALITIES]


def code_fingerprint() -> str:
    """SHA-256 over the source files that determine feature values."""
    digest = hashlib.sha256()
    for name in _FINGERPRINT_SOURCES:
        digest.update((config.PACKAGE_DIR / name).read_bytes())
    return digest.hexdigest()[:16]


def _build_window_features(
    recordings: pd.DataFrame, data_dir: Path = config.DATA_DIR
) -> pd.DataFrame:
    """Features for every window of the given recordings (no split column)."""
    speed = data.load_subset().set_index("path")["speed_hz"]
    rows = []
    for rec in recordings.to_dict("records"):
        recording = data.load_recording(data_dir / rec["path"])
        for w, window in enumerate(data.windows(recording)):
            rows.append(
                {
                    "path": rec["path"],
                    "class": rec["class"],
                    "severity": rec["severity"],
                    "speed_hz": float(speed[rec["path"]]),  # metadata only, never a feature
                    "window": w,
                    **features.extract_window(window),
                }
            )
    return pd.DataFrame(rows)


def attach_splits(table: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Add the split column from `splits`; every row must belong to exactly one split."""
    out = table.drop(columns="split", errors="ignore").merge(
        splits[["path", "split"]], on="path", how="left", validate="many_to_one"
    )
    if out["split"].isna().any():
        missing = sorted(out.loc[out["split"].isna(), "path"].unique())[:3]
        raise ValueError(f"recordings without a split: {missing}")
    return out[META_COLUMNS + features.feature_names()]


def build_feature_table(
    splits: pd.DataFrame | None = None,
    data_dir: Path = config.DATA_DIR,
    limit_per_class: int | None = None,
) -> pd.DataFrame:
    """Uncached table: one row per window, metadata then features in `feature_names()` order."""
    splits = data.load_splits() if splits is None else splits
    if limit_per_class is not None:
        splits = splits.groupby("class", group_keys=False).head(limit_per_class)
    return attach_splits(_build_window_features(splits, data_dir), splits)


def load_feature_table(
    cache: Path = config.FEATURE_CACHE,
    splits: pd.DataFrame | None = None,
    rebuild: bool = False,
) -> pd.DataFrame:
    """Cached feature table with the current split attached. Not committed (derived from data)."""
    splits = data.load_splits() if splits is None else splits
    stamp = cache.with_suffix(".fingerprint")
    fingerprint = code_fingerprint()
    fresh = (
        not rebuild
        and cache.exists()
        and stamp.exists()
        and stamp.read_text(encoding="utf-8").strip() == fingerprint
    )
    if fresh:
        table = pd.read_parquet(cache)
        fresh = set(table["path"]) == set(splits["path"])
    if not fresh:
        table = _build_window_features(splits)
        cache.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(cache, index=False)
        stamp.write_text(fingerprint, encoding="utf-8")
    return attach_splits(table, splits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="ignore the cache and rebuild")
    args = parser.parse_args()

    if not config.SPLITS_FILE.exists():
        data.save_splits(data.make_splits(data.load_subset()))
        print(f"wrote {config.SPLITS_FILE.relative_to(config.ROOT)}")
    start = time.perf_counter()
    table = load_feature_table(rebuild=args.rebuild)
    took = time.perf_counter() - start
    n_feat = len(feature_columns(table))
    print(f"feature table: {len(table)} windows x {n_feat} features ({took:.1f} s)")
    print(table.groupby(["class", "split"]).size().unstack()[list(config.SPLIT_COUNTS)])


if __name__ == "__main__":
    main()
