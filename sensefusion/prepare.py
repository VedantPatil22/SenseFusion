"""Get everything ready in one command, then optionally start the site.

    python -m sensefusion.prepare        # fetch data, build features, train (first time 15-25 min)
    python -m sensefusion.prepare --run  # the same, then start the site at http://localhost:8501

Each step is skipped when its result already exists, so running it again is quick. Options after
--run are passed to Streamlit (the hosted demo uses --server.port 7860).
"""

from __future__ import annotations

import subprocess
import sys

from sensefusion import artifacts, config, get_data, models, train

MODEL_FILES = (
    models.CLASSIFIERS_FILE,
    train.RECONSTRUCT_FILE,
    train.HEALTH_FILE,
    train.CALIBRATION_FILE,
)


def models_ready() -> bool:
    """Every model file exists and passes its integrity check. A host that resets the committed
    manifest while keeping its own retrained files fails this, and is retrained instead."""
    return all(artifacts.verify(f) is None for f in MODEL_FILES)


def _run(*args: str) -> None:
    subprocess.run(args, check=True, cwd=config.ROOT)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    print("1/3 Data: recordings from the official MaFaulDa server")
    get_data.fetch()
    print("2/3 Features")
    _run(sys.executable, "-m", "sensefusion.dataset")
    if models_ready():
        print("3/3 Models: already trained")
    else:
        print("3/3 Models: training (a few minutes)")
        _run(sys.executable, "-m", "sensefusion.train")
    if argv[:1] == ["--run"]:
        print("Starting the site: open http://localhost:8501")
        _run(sys.executable, "-m", "streamlit", "run", "app.py", *argv[1:])
    else:
        print("Ready. Start the site with: python -m streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
