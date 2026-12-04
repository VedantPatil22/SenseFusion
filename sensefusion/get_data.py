"""Download only the MaFaulDa recordings this project uses, straight from the official server.

    python -m sensefusion.get_data

The four official archives (Normal, Imbalance, Horizontal and Vertical Misalignment) hold about
5.8 GB compressed. This reads each archive's file list and then downloads only the 196 recordings
listed in sensefusion/resources/data_subset.csv (about 1.3 GB compressed), using HTTP range
requests. Every recording is checked against its listed size, and the files go into data/, which
git ignores. Nothing is re-published: each person downloads from the source (see DISCLOSURE.md).
"""

from __future__ import annotations

import io
import os
import sys
import time
import urllib.request
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from sensefusion import check_data, config, data

SOURCE = "https://www02.smt.ufrj.br/~offshore/mfs/database/mafaulda/"
# Parallel downloads. Each connection to the server in Brazil is slow over long distances (measured
# about 90 KB/s from India), so several run at once. Override with SENSEFUSION_DOWNLOADS.
WORKERS = int(os.environ.get("SENSEFUSION_DOWNLOADS", "12"))
BUFFER = 8 << 20  # read whole recordings (about 6.7 MB compressed) in one request
RETRIES = 4


class FetchError(RuntimeError):
    pass


class _RangeFile(io.RawIOBase):
    """A remote file that reads byte ranges on demand, so zipfile can open it without a download."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with self._open(method="HEAD") as r:
            self.size = int(r.headers["Content-Length"])

    def _open(self, headers=None, method="GET"):
        req = urllib.request.Request(
            self.url,
            headers={"User-Agent": "SenseFusion-data-fetch", **(headers or {})},
            method=method,
        )
        for attempt in range(RETRIES):
            try:
                return urllib.request.urlopen(req, timeout=120)
            except OSError:
                if attempt == RETRIES - 1:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        with self._open({"Range": f"bytes={self.pos}-{end}"}) as r:
            chunk = r.read()
        buffer[: len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


def open_remote(name: str) -> BinaryIO:
    return io.BufferedReader(_RangeFile(SOURCE + name), buffer_size=BUFFER)


def archive_for(path: str) -> str:
    return f"{path.split('/', 1)[0]}.zip"


def _missing(data_dir: Path, subset: pd.DataFrame) -> pd.DataFrame:
    def complete(row) -> bool:
        f = data_dir / row.path
        return f.is_file() and f.stat().st_size == int(row.bytes)

    return subset[[not complete(r) for r in subset.itertuples()]]


def _extract(open_archive, archive: str, rows: pd.DataFrame, data_dir: Path) -> list[str]:
    done = []
    with open_archive(archive) as raw, zipfile.ZipFile(raw) as z:
        for row in rows.itertuples():
            target = data_dir / row.path
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            try:
                with z.open(row.path) as src, open(part, "wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
            except KeyError as exc:
                raise FetchError(f"{row.path} is not in the official {archive}") from exc
            if part.stat().st_size != int(row.bytes):
                part.unlink()
                raise FetchError(f"{row.path}: size differs from the list (incomplete download?)")
            part.replace(target)
            done.append(row.path)
            print(f"  {row.path}", flush=True)
    return done


def fetch(
    data_dir: Path = config.DATA_DIR,
    subset: pd.DataFrame | None = None,
    open_archive: Callable[[str], BinaryIO] = open_remote,
    workers: int = WORKERS,
) -> list[str]:
    """Download the listed recordings that are not already complete; return the ones fetched."""
    subset = data.load_subset() if subset is None else subset
    todo = _missing(data_dir, subset)
    print(f"{len(subset) - len(todo)} of {len(subset)} recordings already present")
    # One job per archive and worker slice, each with its own connection.
    jobs = []
    for archive, rows in todo.groupby(todo["path"].map(archive_for)):
        for i in range(workers):
            part = rows.iloc[i::workers]
            if len(part):
                jobs.append((archive, part))
    fetched: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done in pool.map(lambda j: _extract(open_archive, j[0], j[1], data_dir), jobs):
            fetched += done
    if check_data.run(data_dir, subset) != 0:
        raise FetchError("some recordings are still missing; run again to resume")
    return sorted(fetched)


def main() -> int:
    start = time.perf_counter()
    try:
        fetched = fetch()
    except (FetchError, OSError) as exc:
        print(f"Download stopped: {exc}. Run the same command again to resume.")
        return 1
    print(f"Fetched {len(fetched)} recordings in {time.perf_counter() - start:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
