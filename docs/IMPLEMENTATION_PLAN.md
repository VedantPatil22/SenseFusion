# Step-by-step implementation plan

Each phase ends with `scripts\check.ps1` (ruff, format, pytest with coverage), a real run, a short
plain-language explanation, three understanding questions, and a stop for approval (the participant's working rules).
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

## Phase 5: pages ✅ all six (M1: Home, Live Monitor, Proof & Limits; M2: pages 3-5)
**M2 pages (4 Dec):** Inside the Estimate (inferred features with ranges, trend chart with observed
solid / inferred dashed band, estimator importances), Recovery & Trust (progress, trust table, range
width before/after, log with estimate vs actual per feature), Blind Spot Map (4 × 7 heatmap, metric
selector, takeaways computed from the data, cell details, current sensor set outlined). Checked in
a real browser with a disconnect → restore flow; 212 tests, 88% coverage.
Blind Spot Map currently uses **tuning** data (5 recordings per cell, labelled as limited); it is
recomputed on test after the freeze. Development result: horizontal misalignment is the weak spot
(singled out 64%, confidently wrong 36% with vibration+sound); speed alone always refuses.

**M1 checkpoint reached (4 Dec):** all six required capabilities work end to end in the app on real
data. Checked in a real browser: disconnect → *Cannot determine* with candidates and a suggested
sensor; amber dashed estimates with ranges; restore → *Recovering 1/3, 2/3* → OK; timed Play;
phone width. 200 tests, 88% coverage.

Found and fixed while checking in the browser: the event log revealed the true condition through
the file path (now neutral names only, tested); impossible negative ranges for levels (clipped at
0, tested); icon font broken by CSS; Streamlit treating `pages/` as an old-style multipage app
(renamed `views/`); a dev-server reload breaking the provenance type check (now checks provenance,
not class identity, tested).

Demo recordings: tuning + calibration (never used for training). **Switch to test recordings after
the Phase 6 design freeze.**

1. Streamlit multipage with `st.navigation`; replay with a timed fragment; models cached
2. Controls wired to the real engine; Evaluation view hidden by default
3. `.streamlit/config.toml` hardening (S9); session isolation test (S8)
4. Tests: every page loads with `AppTest`; controls change engine state

**M1 checkpoint:** all six required capabilities work end to end in the app on real data.

## First-time-user pass and history estimate ✅ (4 Dec, before the freeze)
Asked for after reviewing the site as a newcomer. Built test-first and checked in the browser by
starting from Home as a first-time visitor:
- **Simulator panel** separate from the system's output, stating that SenseFusion is not told what
  you choose; failure controls removed from the sensor panels.
- **Mystery failure:** breaks one random sensor in a random way without saying which; selectors
  lock and show nothing; the answer is revealed only in the Evaluation view. In the browser check it
  injected packet loss on vibration and SenseFusion reported "Vibration: samples lost" on its own.
- **Guide strip** that says what just happened and links the right page (`hints.py`, unit-tested).
- **How to read this screen** (open on the first visit) with a glossary; tooltips on labels.
- **History estimate** (problem statement's "historical context"): the sensor's own last healthy
  reading, up to 4 windows old, chosen per feature against the other-sensor estimate by tuning
  error; calibrated ranges per gap age; cleared on a new recording, kept across loops; also fills the
  "no sensor left" case. Measured (tuning, error ÷ training-average error): vibration 0.20 vs 0.65
  from other sensors; sound 0.10-0.17 vs 0.41; speed ≈0.00 vs 0.07. **Caveat shown on the site:**
  lab recordings are steady for 4.9 s, so history is unrealistically strong here.

## Clarity pass ✅ (4 Dec, after user review of the Live Monitor)
Problem seen: "Likely imbalance" with all sensors OK read as a contradiction, because the guide strip
said "Everything looks healthy" and the next action said "Follow normal inspection procedure".
Fixed: separate *Machine assessment* and *Sensor health* sections; plain explanation under the
verdict; condition-specific next actions (`decision.CONDITION_ACTION`); guide strip says the sensors
are working; quality score in words; Home page map and condition glossary; intro on every page.
Tests first (`test_decision.py`, `test_hints.py`, `test_app.py`); checked in the browser.

## Newcomer and wording review ✅ (4 Dec)
Walked every page at 1280 × 800 as a first-time visitor and read all visible text for stiff or
templated writing. Fixed: Start button below the fold (now at the top of Home); clipped speed
control; long help panel hiding the simulator (glossary moved to its own section); empty Recovery
page (now explains how to see a recovery); raw floats such as 0.8999999999999999 on Proof & Limits
(now rounded percentages, plain row names, tested); code-style sensor-set names on the Blind Spot
Map; a label bug ("rotation rotation speed"); stale "see section 2"; jargon (underhang/overhang
→ inner/outer bearing, "window" → "second" on visitor pages, everyday feature names); middle-dot
timestamps; emoji page icons (now Material icons); bold-led bullet list on Home rewritten as prose;
README now opens with a two-minute "Try it". AI assistance stays disclosed in DISCLOSURE.md.

## Phase 6: design freeze and test-set evaluation ✅ (4 Dec)
Freeze recorded at commit d6b0fd8 (`results/freeze.json`: SHA-256 of the decision code, split file
and model manifest). The test split opens only inside `freeze.test_unlocked`, which refuses if any
of those changed, and logs each opening (`results/test_runs.json`). Run once:
`python -m sensefusion.evaluate --final "Phase 6 final evaluation after design freeze"`.

Final results (36 held-out test recordings, 180 windows; `results/metrics.json`):
- All three sensors: 97.2% balanced accuracy over windows, 35 of 36 recordings right. Fault sets:
  86% coverage, 4% confidently wrong, 9% refused, 0 faults called normal, 0 false alarms.
- Vibration alone or with one other sensor: 92.2%; sound alone 73.3%; speed alone 23.3% (chance).
- **A simpler method wins once:** with vibration + sound (speed lost), filling speed with its training
  average scores 97.2% against our dedicated model's 92.2% (about two recordings). Reported on the site.
- Detection: every failure type on vibration and speed 100%; microphone noise caught by the
  consistency check at medium/strong 100%, mild 5%; no healthy sensor wrongly excluded.
- Range coverage 89-96%; reconstruction beats the training average for all 9 estimators.
- Horizontal misalignment remains the weak spot (singled out 56%, refused 31%, confidently wrong 13%).
- Processing time: 124 ms mean (p95 172 ms) with all sensors, above the 100 ms target.

Demo now replays the test recordings. Development results stay in their own files.

## Phase 6 (original plan): evaluation and tests (M2)
1. `python -m sensefusion.evaluate` writes `results/metrics.json` with provenance (S13)
2. Blind Spot Map data, baselines, coverage, detection rates, timing
3. Freeze design choices before the first test-set run; disclose any later change
4. Held-out-severity stress test if time allows (M3)

## Phase 7: documentation, deployment, handback (M3)
1. README, DISCLOSURE, docs updated with real results
2. Deployment only if the dataset licence allows; hashed lock file (S11)
3. Demo script run-through, screen recording, handback folder (guide §13)

**Progress (4 December 2026)**
- Hashed lock file (S11) done; fresh environment and clean clone pass every check (docs/TESTING.md).
- Plain-language demo guide: docs/DEMO_GUIDE.md.
- Home animation moved from the deprecated `components.html` to `st.iframe` (Streamlit 1.68 warned it
  will be removed); no visible change.
- Not built: the optional unfamiliar-input check (disclosed).
- Fixed two Simulator bugs found while taking screenshots (TDD, tests in `test_app.py`): after visiting
  another page the dropdowns showed "Healthy" while a failure was still active, so choosing Healthy did
  nothing; and choosing Packet loss applied 100% loss while the slider showed 20%. Page code only; the
  design freeze still holds.
- Fonts self-hosted (S31): `static/fonts/` with the OFL licence, `sensefusion/ui_fonts.py`.
- Final review before publishing (docs/TESTING.md): random-action and page fuzzing, server probes,
  history scan, and a first-time-judge pass. Fixed: a crash on Inside the Estimate when every
  sensor is lost; Proof & Limits labelled final test results as "tuning" or "calibration"
  recordings and showed raw "None" cells; the estimate page's model chart was not tied to the rows
  it explains, and it used raw channel names; Recovery & Trust used raw sensor names; the Blind Spot
  Map now says when the "best" sensor set leads by less than one recording. Added
  `python -m sensefusion.check_data`, so people who clone the repo can check their downloaded data.
- Dataset terms checked on the official pages: no licence or redistribution terms are stated, so the
  data stays local; a public demo needs written permission from the MaFaulDa maintainers.
- Waiting on the participant: permission (or not) for a public demo, the screen recording, the
  portal's PPT and video rules, pushing the repository.
