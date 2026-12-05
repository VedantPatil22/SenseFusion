"""First start on a hosting server: prepare the data and models once, then open the site.

A host such as Streamlit Community Cloud starts the app straight from the repository, which holds
no MaFaulDa recordings and no trained models (they are never re-published). When the models are
missing, the site shows a setup screen while a background thread downloads the 196 recordings from
the official UFRJ server and trains the models, the same steps as `python -m sensefusion.prepare`.
On a machine that already has the models (any local run after setup) this module does nothing.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence

import streamlit as st

from sensefusion import config, data, get_data, prepare

Step = tuple[str, Callable[[], None]]


class SetupJob:
    """Runs setup steps once in a background thread and records where it is."""

    def __init__(self, steps: Sequence[Step]):
        self.steps = list(steps)
        self.step = "Waiting to start"
        self.error: str | None = None
        self.done = False
        self.started_at: float | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None:
                return
            self.started_at = time.time()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _run(self) -> None:
        for name, action in self.steps:
            self.step = name
            try:
                action()
            except Exception as exc:  # shown on the setup screen
                self.error = f"{type(exc).__name__}: {exc}"
                return
        self.step = "Done"
        self.done = True


def _module(name: str) -> Callable[[], None]:
    return lambda: subprocess.run([sys.executable, "-m", name], check=True, cwd=config.ROOT)


STEPS: list[Step] = [
    ("Downloading the recordings from the official MaFaulDa server", get_data.fetch),
    ("Building the features", _module("sensefusion.dataset")),
    ("Training the models", _module("sensefusion.train")),
]


def needed() -> bool:
    return not prepare.models_ready()


_JOB: SetupJob | None = None
_JOB_LOCK = threading.Lock()


def current_job() -> SetupJob:
    """The setup job for this server, shared by every visitor. Called only while setup is needed,
    so a job that already finished is stale (an update reset the models) and is replaced."""
    global _JOB
    with _JOB_LOCK:
        if _JOB is None or _JOB.done:
            _JOB = SetupJob(STEPS)
        return _JOB


def _recordings_present() -> int:
    subset = data.load_subset()
    return sum((config.DATA_DIR / p).is_file() for p in subset["path"])


def show() -> None:
    job = current_job()
    job.start()
    st.title("SenseFusion is setting up")
    st.markdown(
        "This server has just started or been updated, so it is preparing the demo: it downloads "
        "the 196 lab recordings it uses from the official MaFaulDa server (Federal University of "
        "Rio de Janeiro), unless it already has them, and trains its models. That takes a few "
        "minutes when the recordings are already here, and about 20 to 30 minutes when they are "
        "not. The site opens by itself when it is ready."
    )

    @st.fragment(run_every=5)
    def status() -> None:
        if job.done:
            st.rerun(scope="app")
        if job.error:
            st.error(f"Setup stopped at: {job.step}. {job.error}")
            st.caption("Reboot the app from its menu to try again; finished downloads are kept.")
            return
        n = _recordings_present()
        st.progress(n / 196, text=f"Recordings downloaded: {n} of 196")
        elapsed = int(time.time() - (job.started_at or time.time()))
        st.markdown(f"**Now:** {job.step}  \nRunning for {elapsed // 60} min {elapsed % 60} s.")

    status()
