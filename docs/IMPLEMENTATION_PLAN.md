# Step-by-step implementation plan

Each phase ends with `scripts\check.ps1` (ruff, format, pytest with coverage), a real run, a short
plain-language explanation, three understanding questions, and a stop for approval (CLAUDE.md).
Tests are written first (see TESTING.md). Status: ✅ done, 🔄 in progress, ⬜ not started.

## Phase 0: setup ✅
- Python 3.12 virtual environment, pinned requirements, project layout
- Config, README, DISCLOSURE, placeholder app
- Test layers (unit / integration), coverage, check script, git repository
- Docs set: product plan, design, architecture, testing, security review, this plan

## Phase 1: data, splits, features ✅ (M1)
Result: 196 recordings → 980 windows × 63 features, no NaN; 53 tests pass, 91% coverage.
Findings: sampling rate is **51.2 kHz** (not 50 kHz); splits now also balanced by speed.

1. **Verify the data:** sampling rate from tachometer vs filename speed; columns; shape; NaN; outliers
2. **Loader** `data.load_recording(path)`: validated float32 array (samples × 8); clear errors for bad files
3. **Splits** `data.make_splits(subset, seed)`: per class 26 / 5 / 9 / 9 whole recordings, spread
   across speed bins and severities; saved to `sensefusion/resources/splits.csv`; deterministic
4. **Windows** `data.windows(recording)`: 5 non-overlapping windows of 50,000 samples (0.98 s)
5. **Features** `features.extract(modality, signals)`: vibration 9 × 6 channels, sound 8, speed 1;
   each modality reads only its own channels
6. **Feature table** `dataset.load_feature_table()`: one row per window, Parquet cache keyed to a code
   fingerprint; the split is attached at load time so it can never be stale
7. Tests: split counts, no overlap, determinism, severity spread; feature maths on known signals; modality
   independence; real-data sampling-rate check; feature table has no NaN and no metadata leakage

## Phase 2: classifiers and baselines ✅ (M1)
Result (tuning split, 20 recordings / 100 windows, chance 0.25): any combination with vibration 0.90
balanced accuracy; sound 0.64; sound+speed 0.54; speed alone 0.25 (no speed leak). The per-combination
model beats zero-fill by 0.13 to 0.39 in 4 of 6 cases and ties in 2 (only speed missing; only speed
left). It beats mean-fill only when vibration is missing (sound 0.64 vs 0.25, sound+speed 0.54 vs 0.25);
with vibration present, mean-fill ties it. All 3-sensor errors are 2 whole recordings at about 12 Hz.

1. `python -m sensefusion.train`: 7 random forests (one per non-empty sensor combination) on train
   windows; hyperparameters chosen by **grouped 5-fold cross-validation inside train** (grouped by
   recording). Changed from "tune on tuning recordings": 5 per class is too few to choose
   hyperparameters without overfitting them; the tuning split stays an untouched check.
2. `python -m sensefusion.evaluate`: per-combination scores and zero-fill / mean-fill baselines on
   tuning; test split locked
3. Artifact manifest with SHA-256 and feature-code fingerprint, checked before every load; model
   binaries kept out of git (SECURITY_REVIEW S3, S4)
4. Tests: classifier rejects inferred features; fit refuses non-train rows (S6); only modality
   columns used (S19); models reload identically and from a fresh process

## Phase 3: failures, health, reconstruction (M1 part)
1. Failure injector: Disconnect and Noise (M1); Stuck and Packet loss (M2)
2. Health checks: missing fraction, flatness or repetition, clipping, out-of-range level; thresholds from
   train + tuning recordings of all four conditions; quality score
3. Cross-sensor estimator: 9 random-forest regressors (target modality × source set)
4. Tests: detection never sees the injected label; degraded sensors excluded; estimates labelled Inferred

## Phase 4: uncertainty, refusal, recovery (M1 part)
1. Split-conformal ranges per estimator and feature (one random window per calibration recording)
2. Class-conditional fault sets per classifier
3. Decision rules and next actions; suggested sensor from tuning data
4. Recovery: 3 clean windows, estimate vs actual, trust (hits + 1) / (total + 2), range adaptation
5. `Engine.step` tying it together
6. Tests: conformal quantile on a known example; no sensors → Cannot determine; faulty return does not
   update trust; hidden signal never reaches the engine

## Phase 5: pages (M1 = Home, Live Monitor, basic Proof & Limits; M2 = pages 3-5)
1. Streamlit multipage with `st.navigation`; replay with a timed fragment; models cached
2. Controls wired to the real engine; Evaluation view hidden by default
3. `.streamlit/config.toml` hardening (S9); session isolation test (S8)
4. Tests: every page loads with `AppTest`; controls change engine state

**M1 checkpoint:** all six required capabilities work end to end in the app on real data.

## Phase 6: evaluation and tests (M2)
1. `python -m sensefusion.evaluate` writes `results/metrics.json` with provenance (S13)
2. Blind Spot Map data, baselines, coverage, detection rates, timing
3. Freeze design choices before the first test-set run; disclose any later change
4. Held-out-severity stress test if time allows (M3)

## Phase 7: documentation, deployment, handback (M3)
1. README, DISCLOSURE, docs updated with real results
2. Deployment only if the dataset licence allows; hashed lock file (S11)
3. Demo script run-through, screen recording, handback folder (guide §13)
