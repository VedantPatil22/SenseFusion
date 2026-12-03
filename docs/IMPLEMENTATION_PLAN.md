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

## Phase 3: failures, health, reconstruction ✅ (M1 part, plus two M2 items)
Result (calibration split, 36 recordings, which the thresholds never saw):
- Vibration and speed: every failure type caught in 100% of windows, including mild noise; 0 false
  alarms in 180 clean windows each.
- Sound: disconnect, stuck, packet loss and replay 100%; **added noise mostly missed** (1.7% mild, 7.8%
  strong); false alarms 0.6% (1 of 180). See SECURITY_REVIEW S24 for the proposed fix.
- Reconstruction: all 9 estimators beat the training average (normalised MAE). Best: speed from
  vibration 0.10 vs 0.89. Weakest: vibration from speed 0.74 vs 0.82, with 20 of 54 features Unknown.

1. Failure injector `failures.inject`: Disconnect, Noise, **Stuck and Packet loss (pulled forward from
   M2)**, plus Replay (to test S2)
2. Health checks `health.HealthMonitor`: 8 checks, quality score; thresholds from train + tuning
   recordings of all four conditions; never told which failure was injected
3. Cross-sensor estimators `reconstruct`: 9 random-forest regressors; features no better than the
   training average become Unknown (decided on tuning, reported on calibration)
4. Shared `artifacts.py`: every saved model hash-checked before loading (S3)
5. Tests: detector signature has no failure argument; degraded sensors return no features; estimates are
   `InferredFeatures`; estimators refuse inferred inputs; fit only on train

## Phase 4: uncertainty, refusal, recovery ✅ (M1 part)
Results (fault sets and ranges on tuning, 20 recordings; consistency on 144 calibration windows not
used for the ranges). Target level 90%; measured, not promised:
- 3-sensor fault sets: coverage 0.86, correct single answer 0.86, **confident-wrong 0.05** (was 0.10
  as plain accuracy errors), refused 0.09, 0 missed faults, 0 false alarms.
- Vibration alone: confident-wrong 0.12, 3 faults called normal. Sound alone refuses 85%; speed alone
  refuses 100% and is never confidently wrong.
- Feature-range coverage 0.86 to 0.94 per estimator; worst single feature 0.67.
- Consistency check: noisy microphone now excluded in 100% of medium/strong-noise windows (was 5%
  and 8%), 9% mild; healthy sensors wrongly demoted 0%; clean microphone excluded 2.8%.
- Engine: about 85 ms per window with all sensors.

Changes made while building (all tested): consistency compares against **one other sensor at a
time**; only **informative** estimators (median tuning skill ≥ 0.5) may judge; **at most one**
sensor demoted per window when three are healthy. Each fixed a measured problem (healthy sensors
demoted up to 13%; severe imbalance mistaken for a bad vibration sensor).

0. **Cross-sensor consistency check (approved 3 Dec):** after the conformal ranges exist, compare
   each OK sensor's observed features with the estimate from the other OK sensors; if too many
   features fall outside their calibrated range, mark the sensor Degraded ("inconsistent with other
   sensors"). Threshold set on tuning recordings, false alarms and noise detection reported on
   calibration. Only works while at least one other sensor is OK; with a single sensor left it
   cannot run, and that is shown. Addresses SECURITY_REVIEW S24, S25 and S1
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
