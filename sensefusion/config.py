"""Project-wide paths and constants.

Dataset facts below were checked against the real files in Phase 1 (see
tests/integration/test_data_pipeline.py). Where they differ from the dataset's secondary
documentation, the measured value is used and the reason is noted.
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent
DATA_DIR = ROOT / "data"  # raw recordings, never committed
SUBSET_MANIFEST = DATA_DIR / "subset_manifest.csv"  # written at extraction time; marks data present
# Committed list of the recordings used (paths and sizes only, no data), so splits are reproducible.
SUBSET_LIST = PACKAGE_DIR / "resources" / "data_subset.csv"
SPLITS_FILE = PACKAGE_DIR / "resources" / "splits.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
FEATURE_CACHE = ARTIFACTS_DIR / "cache" / "features.parquet"
RESULTS_DIR = ROOT / "results"

# The four conditions in scope (folder names in MaFaulDa).
CLASSES = ("normal", "imbalance", "horizontal-misalignment", "vertical-misalignment")

# Recording format.
# Secondary sources say 50 kHz. Measured: tachometer speed at 50 kHz reads 2.4% below the speed in
# every filename (= 50/51.2), and agrees within ~1% at 51.2 kHz. So 51.2 kHz is used.
SAMPLE_RATE_HZ = 51_200
RECORDING_SAMPLES = 250_000  # observed in every file checked (about 4.88 s at 51.2 kHz)
WINDOW_SAMPLES = 50_000  # about 0.98 s; gives exactly 5 non-overlapping windows per recording
WINDOWS_PER_RECORDING = RECORDING_SAMPLES // WINDOW_SAMPLES
WINDOW_SECONDS = WINDOW_SAMPLES / SAMPLE_RATE_HZ

# Column order in each CSV (no header row). Checked in Phase 1: column 1 is a clean
# one-pulse-per-revolution tachometer; columns 2-7 accelerometers; column 8 microphone.
COLUMNS = (
    "tachometer",
    "underhang_axial",
    "underhang_radial",
    "underhang_tangential",
    "overhang_axial",
    "overhang_radial",
    "overhang_tangential",
    "microphone",
)
TACHOMETER_PULSES_PER_REV = 1

# Modalities: each one's features use only its own channels.
MODALITIES = {
    "vibration": COLUMNS[1:7],
    "sound": ("microphone",),
    "speed": ("tachometer",),
}

# Whole-recording split per class. Changed from the guide's 60/10/15/15 because
# class-conditional conformal sets at 90% need at least 9 calibration recordings per class.
SPLIT_COUNTS = {"train": 26, "tuning": 5, "calibration": 9, "test": 9}
CONFORMAL_LEVEL = 0.90
RANDOM_SEED = 42
