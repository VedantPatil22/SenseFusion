# SenseFusion: Complete Build Guide
**Know What You Don't Know.** SpectoV SNH '26, problem SNH-AI-04. Version 3, 2 December 2026.

This is the **only design document**. `reference/PROJECT_BRIEF.md` holds rules, sources, dataset notes, Git commands and chat history only. Official screenshots in `reference/images/` outrank both. Everything here is a **proposed design that is not yet built or tested**. Claude Code must check it against the real dataset first and may propose changes.

## 1. What it is
**Yes, it is a website:** a multi-page web app built in Python with Streamlit. It runs in a browser, first on your laptop, then optionally on Streamlit Community Cloud. No hardware.

**User:** a maintenance technician monitoring a rotating machine.
**Problem:** when a sensor fails or gets noisy, can the technician still trust the assessment?
**Solution:** assess the machine from usable sensors only, estimate the missing sensor's key measurements with a range, label what is Observed / Inferred / Unknown, refuse when evidence is weak, and check itself when the sensor returns.
**Value (potential, not proven):** helps decide what to inspect and which sensor to repair first.

## 2. Scope
**Must have:** four conditions (normal, imbalance, horizontal misalignment, vertical misalignment); three modalities; failure injection; detection; reliability; reconstruction; uncertainty; refusal; recovery; six pages (M1 delivers three of them; see section 2b); baselines; real results.
**Stretch only after all must-haves work:** bearing faults, extra failure types, report download.
**Out of scope:** hardware, camera, deep learning, LLM features, login, database, machine control.

The official camera example is only an example. The expected output asks for at least three modalities.

| Modality | MaFaulDa columns (verify) |
|---|---|
| Vibration (one modality, 6 channels) | 2-7 |
| Sound | 8 (microphone) |
| Rotation speed | 1 (tachometer) |

## 2b. Build order: MVP first
Build in three milestones. Do not start a later one until the earlier one runs end to end in the app on real data.

**M1: core loop (target: end of 3 Dec).** A simple version of **all six required capabilities**, so a valid submission exists even if M2 is unfinished:
- 4 conditions, 3 modalities, recorded-data replay
- Failure injector with Disconnect and Noise
- Basic health checks (OK / Degraded / Missing) and a quality score
- Classifiers for each sensor combination (3.5)
- Cross-sensor estimator for the missing modality (no history yet), labelled Inferred
- Simple conformal ranges and a "Cannot determine" rule
- Simple recovery check (estimate vs real reading, trust counter)
- Pages: Home, Live Monitor, and a basic Proof & Limits with the zero-fill and mean-fill baselines
- Tests for splits, leakage and labels

**M2: full required design (target: end of 4 Dec).** Stuck and packet-loss failures, history estimator, per-class fault sets, range adaptation, unfamiliar-input check, pages 3, 4 and 5, full evaluation.

**M3: polish (5 Dec).** UX polish, extra tests, held-out severity test, deployment if allowed, documentation, demo, handback.

If M1 is not working by the end of 3 Dec, stop adding features and fix M1. Report any cut to me before doing it.

## 3. How the engine works
```
Recorded data -> 1 s window replay -> failure injector -> health checks
 -> features per usable modality
      -> unfamiliar-input check -> fault classifier (OBSERVED features only) -> decision
      -> reconstructor -> estimated features + ranges (INFERRED)
 sensor returns -> health checks -> compare with estimate -> update trust and range
```

### 3.1 Data and splits
- Inspect real folder names, counts, columns, sampling rate and license first. Expected: 8 columns, 50 kHz, 5 s per recording. Do not assume.
- Pick a subset covering all four classes and a spread of speeds and severities. The normal class is likely much smaller; report counts.
- Split **whole recordings** before windowing: 60% train, 10% tuning, 15% calibration, 15% test. Stratify by class and, where counts allow, severity. Fixed random seed; save the split file.
- Check for duplicate files. If counts are too small for these splits, tell me and propose a change.
- 1 s non-overlapping windows. Windows from one recording are related, so report recording counts as well as window counts.
- If time allows, a separate stress test holding out one severity level, with models retrained without it.

### 3.2 Features
Each modality's features must use **only its own channels**. In particular, vibration and sound features must not need the tachometer, or they would disappear when it fails.
- Vibration, per channel: RMS, peak-to-peak, kurtosis, crest factor, fixed frequency-band energies, dominant frequency
- Sound: RMS, zero-crossing rate, spectral centroid, band energies, dominant frequency
- Speed: rotation frequency from tachometer pulses (verify pulses per revolution)

Keep the set small. Fit all scaling on training data only.

### 3.3 Failure injector
Per sensor: **Disconnect** (no data), **Noise** (adjustable), **Stuck** (constant), **Packet loss** (missing chunks), **Restore**. It changes a copy of the signal. Detection code must never be told which failure was injected.

### 3.4 Health checks and reliability
- Status: **OK / Degraded / Missing**
- Checks: missing-value fraction, flat or repeated signal, clipping, values or noise level outside healthy limits
- Set thresholds from training and tuning recordings of **all** conditions, so a real fault is less likely to be mistaken for a bad sensor
- Reliability: show which checks passed, plus a quality score based on distance from clean reference data. Call it a **quality score, not a probability**. Also show that sensor's single-sensor tuning accuracy.
- Degraded and Missing sensors are excluded from inference
- Report detection rate and false alarm rate for each failure type, including mild noise, using test data

### 3.5 Fault classifier
Seven random forest models, one for each non-empty combination of the three modalities. No usable sensor means Unknown. **Never feed reconstructed features into the classifier as evidence.** This is "adaptive": the system switches model and estimator as sensors change.

### 3.6 Reconstruction (temporary representation)
- Estimate the missing modality's summary features, not raw waveforms
- Cross-sensor estimator: random forest regressor for each target and available-source combination (9 models)
- Historical estimator: last healthy reading of the target from the **same recording**, with its age shown. The official example mentions historical context.
- For each target, source set and feature, choose the better estimator on **tuning** data. Evaluate history at realistic gap ages. If no history exists, use cross-sensor only.
- Clear history when the recording or session changes
- Replay within one 5 s recording is steady, so history may look unrealistically strong. State this.
- The estimate is temporary: remove it when the real sensor is restored
- If an estimate is no better than a training-average baseline, mark it Unknown

### 3.7 Uncertainty
**Feature ranges (split conformal):** for each estimator and feature, take absolute errors on calibration recordings (one randomly chosen window per recording, fixed seed). With n errors, the half-width is the k-th smallest, k = ceil((n+1)*0.9). If k > n, show Unknown. For history, calibrate by gap age; beyond calibrated ages show Unknown. Calibrate the same estimator that is shown. These are per-feature ranges, not a joint guarantee.

**Fault sets:** for each of the 7 classifiers, use score = 1 - probability of the true class, with a separate threshold per class (same formula, calibration data only). If a class has too few calibration recordings (under 9 at 90%), always keep that class in the set.

**Coverage warning:** conformal results rely on calibration and new data being comparable. Windows within recordings are related, and unfamiliar conditions or degraded signals can break coverage. Report measured test coverage; do not promise 90%.

### 3.8 Decision rules
| Situation | Output | Next action |
|---|---|---|
| No usable sensor | Cannot determine | Restore sensors; inspect manually |
| Unfamiliar input | Cannot determine | Inspect manually |
| Fault set has 0 or 2+ classes | Cannot determine, show candidates | Inspect; restore the suggested sensor |
| One class, but a sensor is not OK | Likely [class], verify manually | Inspect and repair sensor |
| One class, all sensors OK | Likely [class] | Follow normal inspection procedure |

- Unfamiliar check: Isolation Forest per sensor combination, threshold set on tuning data. It cannot catch every unknown.
- Suggested sensor: the added modality that, on **tuning** data, most often separates the current candidates. If none helps, say so.
- Estimate labels: **Estimate usable** (passes a tuning-set error limit and recent trust), **Verify manually** (weaker), **Unknown**. These describe an estimate, never machine safety.

### 3.9 Recovery and recalibration
1. Wait for 3 consecutive clean windows from the returned sensor
2. Compare each with the estimate computed from the **other** sensors (or history frozen before the failure), never using the new reading as input
3. Record error and inside/outside range
4. Update trust per target and source set: (hits + 1) / (total + 2). Count each feature comparison, and show the count
5. Adapt each range level: alpha_new = alpha + gamma * (0.1 - err), where err is 1 if outside, else 0. Use a small gamma (start 0.02), keep alpha within limits that the calibration count supports, and recompute the width from calibration errors
6. Switch back to observed values

A still-faulty sensor must not update trust. This adjusts ranges and trust; it does **not** retrain the fault classifier. A few updates do not prove improvement. Provide "Reset session".

### 3.10 Blind Spot Map
Rows: 4 conditions. Columns: 7 sensor combinations. Cell: percentage of test windows where the fault set contains only the correct class. Also show confident-wrong rate, refusal rate and recording count. Compute from saved test results. Label limited counts. It shows what this model separated on this data, not a physical limit. Live sensor suggestions use the tuning-data version, not this one.

## 4. Pages
**Every page:** sidebar navigation, "Recorded data replay" badge, shared session state. Status uses text and icon as well as colour. Labels: Observed (solid), Inferred (dashed), Unknown (grey). Plain English with short tooltips. Large readable charts. Check at laptop and narrow widths.

### Page 1: Home
- **Purpose:** a judge understands the project in 30 seconds
- **Shows:** title, one-line pitch, problem, target user, solution, key features, 4-step "how to try it", simple flow diagram, potential impact, tech stack, prototype notice
- **Controls:** "Start demo" button
- **Done when:** no jargon is needed to understand it

### Page 2: Live Monitor (main page)
- **Top banner:** condition or "Cannot determine", evidence level, next action
- **Three sensor cards:** status, quality score with reasons, latest signal chart, label. A missing signal shows a gap, never fake waveform
- **Controls:** choose recording, Start / Pause / Reset, speed; per sensor: Disconnect, Noise, Stuck, Packet loss, Restore
- **Panels:** fault candidates, sensors used, active model, suggested sensor, event log, processing time
- **Hidden by default:** "Evaluation view" showing the recording's true label and hidden signal, marked "Not used by the system"
- **Done when:** every control changes the real pipeline

### Page 3: Inside the Estimate
- **Choose:** a missing or degraded sensor
- **Shows:** inferred features with ranges, estimator used (other sensors or history), history age, source sensors, estimate label, trend chart (observed solid, inferred dashed with range band)
- **Explains:** important inputs for the model overall (not proof of cause for this one case)
- **Empty state:** "All sensors healthy. Break one on Live Monitor."
- **Done when:** inferred values cannot be mistaken for measurements

### Page 4: Recovery & Trust
- **Shows:** recovery progress (1/3, 2/3, 3/3), estimate vs actual, inside/outside range, errors, trust before and after with count, range width before and after, history log
- **Controls:** Reset session
- **Done when:** numbers change only from real comparisons, and a faulty return is rejected

### Page 5: Blind Spot Map
- **Shows:** heatmap, metric selector (correctly singled out / confident wrong / refused), counts, plain-language takeaway generated from results
- **Controls:** click or select a cell for details; highlight the current sensor combination
- **Done when:** every cell traces to the saved results file

### Page 6: Proof & Limits
- **Shows:** comparison with baselines, balanced accuracy, macro F1, confusion matrices, reconstruction error, range coverage and width, fault-set coverage, refusal rate, confident-wrong rate, false alarms, missed faults, detection results, processing time
- **Also:** data split, architecture diagram, limitations, scalability, disclosures
- **Done when:** weak results are visible too

## 5. Evaluation
- **Baselines:** (a) fill missing features with zeros, (b) fill with training averages, (c) classifier on remaining sensors only, (d) reconstruction vs training average and vs last observed
- (a) and (b) use the three-sensor model. (c) is the engine's own classifier route, so compare it with and without the refusal rule
- Also report **speed-only** accuracy to check whether lab speed settings leak class information
- Normalize reconstruction error using training statistics before combining features
- A **confident-wrong** result is a one-class fault set that is incorrect
- Missed fault: a fault confidently called normal. False alarm: normal confidently called a fault. Report refusals separately
- Show accuracy **together with** refusal rate, because refusing hard cases can inflate accuracy
- Freeze all choices before running the test set. If you change the design after seeing test results, disclose it
- `python -m sensefusion.evaluate` writes `results/metrics.json`; pages read from it
- **Improvement is not guaranteed.** If a baseline wins, report it

## 6. Technical structure
```
app.py                    # Streamlit entry, st.navigation
pages/                    # 6 page files
sensefusion/              # data, features, failures, health, models,
                          # reconstruct, uncertainty, decision, recovery, evaluate
tests/
artifacts/                # saved models and thresholds
results/                  # metrics.json, plots
demo_data/                # small replay set, only if terms permit sharing
docs/                     # architecture, results, limitations
README.md  DISCLOSURE.md  requirements.txt  .gitignore
```
Tools: Python, NumPy, SciPy, pandas, scikit-learn, Streamlit, Plotly, joblib, pytest, ruff. Replay with a timed Streamlit fragment. Load saved models once (cache). No training inside the app. Keep each user's session separate.

**Dataset (the user supplies it):** the data is not in this pack and is not provided by SpectoV. The user downloads MaFaulDa from the official page after checking its terms and puts it in `data/`. Claude Code must inspect it first (folders, columns, counts, sampling rate, classes, size), must not download or fabricate other data without asking, and must record the source and terms in `DISCLOSURE.md`. SpectoV's Rules require the participant to hold the rights to any third-party dataset.

**Required tests:** no recording in two splits; features of one modality unaffected by changing another; classifier never receives inferred features; hidden signal never reaches inference; conformal quantile on a small known example; no sensors gives Unknown; faulty returned sensor does not update trust; each page loads.

**.gitignore:** `venv/ .venv/ __pycache__/ .pytest_cache/ .env .streamlit/secrets.toml data/ reference/ handback/`

**Deployment:** check the dataset's terms **before** publishing any data, including `demo_data/`; check whether sharing trained models is allowed too. Watch repository file sizes and hosting resource limits. If you cannot deploy, submit the local app, repository and video (the screenshot says live demo "where applicable"; check the portal).

## 7. Requirement coverage
### Problem statement
| Requirement | Where | Evidence |
|---|---|---|
| Detect missing/degraded | 3.4, page 2 | Detection and false alarm rates |
| Estimate reliability | 3.4, page 2 | Checks, quality score, single-sensor accuracy |
| Temporary representation | 3.6, page 3 | Features removed on restore |
| Quantify uncertainty | 3.7, pages 2-3 | Ranges, fault sets, coverage |
| Never present inference as observation | 3.5, all pages | Labels and tests |
| Recalibrate on return | 3.9, page 4 | Before/after log |
| At least 3 modalities | 2 | Vibration, sound, speed |
| Intentional failure | 3.3, page 2 | Live controls |
| Adaptive reconstruction | 3.5-3.6 | Estimator switches with sensors |
| Uncertainty visualization | Pages 2-3 | Candidates and range bands |

### Project requirements and judging
| Item | Where |
|---|---|
| Problem, users, solution, features, impact | Home, README |
| Technical implementation, technologies | Proof page, docs |
| Working demonstration | Live Monitor, video |
| Technical Implementation 25% | Section 3, tests |
| Innovation 20% | Refusal, Blind Spot Map, recovery check |
| Problem Solving & Impact 20% | Technician next actions, baselines |
| User Experience 15% | Section 4 |
| Scalability & Feasibility 10% | Modular modules, timing; note that models grow as 2^N - 1 with N modalities, and new machines need new data |
| Presentation 10% | Demo script, PPT, video |
| Disclosure and understanding | `DISCLOSURE.md`, learning notes per phase |

Covering requirements does not guarantee any score.

## 8. Weaknesses of existing approaches that this project addresses
"Typical system" means a common simple monitoring or ML pipeline, not a survey of any named product. The project **addresses or reduces** these weaknesses within the prototype's limits. It does not eliminate them, and no claim should be stronger than the measured results.

| # | Typical weakness | What SenseFusion does | Evidence to show | Still open |
|---|---|---|---|---|
| 1 | Reports only "Sensor unavailable" and stops | Switches to a model for the remaining sensors and estimates missing measurements | Results with each sensor removed, against baselines | Some faults cannot be separated |
| 2 | Silently fills gaps with zeros or averages, which can mislead the model | Keeps estimates out of the classifier; compares against zero and average filling | Baseline table | Less information than a working sensor |
| 3 | Trusts noisy, stuck or dropped data as if real | Health checks; excludes degraded sensors | Detection and false-alarm rate per failure type | Subtle degradation can pass |
| 4 | Guessed values look like measurements | Observed / Inferred / Unknown labels and styles, backed by tests | Screens and tests | Users may still over-trust |
| 5 | Forces one answer with no uncertainty | Ranges, candidate fault sets and "Cannot determine" | Coverage, refusal and confident-wrong rates | Coverage can fail on new conditions; may refuse too often |
| 6 | Confidence numbers that are never checked | Calibration on separate data; coverage measured on test data | Coverage table | No guarantee |
| 7 | Nobody knows which sensor matters for which fault | Blind Spot Map; suggested sensor | The map, from saved results | True for this data and model only |
| 8 | No check after a sensor is repaired | Waits for clean readings, compares with estimate, updates trust and range | Recovery log | Few samples; classifier is not retrained |
| 9 | Unfamiliar conditions treated as known classes | Unfamiliar-input check | Flag rate on test and any held-out data | Some unfamiliar cases look familiar |
| 10 | Accuracy reported without refusals or false alarms | Accuracy shown with refusal, confident-wrong, missed and false-alarm rates | Proof & Limits page | Small test counts |
| 11 | Black-box output with no reason or next step | Shows sensors used, evidence level, next action | Live Monitor | Explanations are limited |

**The project's own limitations (show these honestly):** lab data only; artificially injected failures; four fault classes; no live hardware; new machines need new data and validation; it cannot create information that the remaining sensors do not carry; it is not a safety system.

**Wording:** say "addresses", "reduces" or "makes visible". Do not say "solves", "eliminates" or "guarantees".

## 9. Time estimate
These are rough planning estimates, not measured. They cover your active time with Claude Code, including review and testing. Downloads, waiting for usage limits to reset, and major debugging are extra. Pro has usage limits, so spread the work out.

| Phase | Work | Hours |
|---|---|---|
| 0 | Setup, plugins, data download check | 1-2 |
| 1 | Data inspection, splits, features | 2-3 |
| 2 | Classifiers and baselines | 2-3 |
| 3 | Failures, health checks, reconstruction | 2-3 |
| 4 | Uncertainty, refusal, recovery | 2-4 |
| 5 | Six-page website | 3-5 |
| 6 | Evaluation and tests | 2-4 |
| 7 | README, disclosure, deployment, handback | 1-2 |
| **Total** | | **15-26** |

| Date | Target |
|---|---|
| 1 Dec (tonight) | Phase 0; start data download |
| 2 Dec | Phases 1-2 |
| 3 Dec | Phases 3-4 |
| 4 Dec | Phase 5 and 6; feature freeze |
| 5 Dec | Phase 7, screen recording, PPT, video |
| 6 Dec | Final checks and submit early |

**MVP target:** M1 (section 2b) working by the end of 3 Dec. The hour ranges above include M2 and M3.

**If behind:** drop stretch items, then packet loss, extra styling, held-out severity test, then public deployment (only if the portal allows). Never drop required capabilities, honest labels or testing. Reserve 5-6 December for submission material.

## 10. Plugins, setup and testing tools
**Claude Pro** includes Claude Code (verify at purchase). **No plugin is compulsory**, and no plugin makes the project accurate by itself. Each adds context cost, so install few. Disclose every plugin in `DISCLOSURE.md`. Choices come from catalog descriptions and are untested.

| Priority | Plugin | When | Note |
|---|---|---|---|
| 1 | Probabl Skills (community) | Phases 1-4 and 6 | Skills for auditing, evaluating and testing ML pipelines; skills only, no hooks listed |
| 2 | frontend-design (Anthropic) | Phase 5 | Tell it to stay within Streamlit |
| 3, optional | code-review (Anthropic) | Phase 6 | Built for pull requests; use only if working with PRs |

**Not recommended:** `learn` (adds a session-start hook and may slow work; use the phase explanation step instead), the Kobiton mobile testing plugin (this is a website), and service connectors such as Slack or Notion.

```
/plugin install frontend-design@claude-plugins-official
```
For Probabl Skills, search the `/plugin` Discover tab. If absent, add it at https://claude.ai/customize/plugins with the same account and restart Claude Code (sync needs v2.1.273 or later). Read each plugin's details before installing. Guide: https://code.claude.com/docs/en/discover-plugins

**Testing needs no plugin:** use pytest, ruff, Streamlit's `AppTest` for basic page checks, the evaluation script, and a final run in a fresh virtual environment.
```bash
python -m venv venv
venv\Scripts\activate.bat          # Windows Command Prompt
source venv/bin/activate            # macOS/Linux
python -m pip install numpy scipy pandas scikit-learn streamlit plotly joblib pytest ruff
python -m pip freeze > requirements.txt
```
After each phase run `pytest` and `ruff check .`, show real output, fix failures instead of weakening tests. Tests show the code behaves as designed, not that the model is good; the held-out test results are the evidence for that.

## 11. Prompts for Claude Code
Use one at a time. Test and understand each phase before the next.

**Start (first message):**
> Read CLAUDE.md, SENSEFUSION_BUILD_GUIDE.md, reference/PROJECT_BRIEF.md and the images. Summarise the requirements and flag any technical problem in the design. The dataset is in data/ (if it is not there, tell me). Inspect it first: folders, columns, file counts, sampling rate, classes and size. Do not download or create any other data without asking me. Ask for my OS, RAM, free storage and Python level. Then propose a plan that follows the MVP-first order in section 2b. Do not write code until I approve.

**Each phase (replace N):**
> Do Phase N only, following the build guide. Run `pytest`, `ruff check .` and the code, show me the real output, and tell me what failed or is weak. Then explain what you built in simple words and ask me 3 questions to check my understanding. Stop for my approval.

Phase-to-section map (build order within phases follows section 2b): 0 = sections 6 and 10; 1 = 3.1-3.2; 2 = 3.5 and 5; 3 = 3.3, 3.4, 3.6; 4 = 3.7-3.10; 5 = section 4; 6 = section 5 and tests; 7 = sections 6, 12, 13.

**Final audit:**
> Audit the project against section 7 and the official images. For every requirement give pass, partial or fail with the file or screen as evidence. Search for hardcoded results, data leakage and inferred values shown as observed. Run the app and tests from a clean environment. Don't claim anything you didn't run.

## 12. Demo script (about 3 minutes; check the portal's video limit)
1. Problem and user
2. All sensors healthy
3. Break one sensor where real results show inference still works
4. Show Observed vs Inferred and the range
5. Show a case that really produces "Cannot determine"
6. Restore and show the recovery check
7. Blind Spot Map, one honest result against baselines, limitations

If no suitable case occurs, show what really happens.

## 13. Handback for PPT and video
At the end, ask Claude Code:
> Create a handback/ folder and zip it with: README.md, DISCLOSURE.md, architecture diagram, results/metrics.json, result plots, screenshots of all six pages including failure, refusal and recovery states, limitations, test output, the final audit, repository and live demo links, and a one-page summary of what actually works. Exclude data, secrets and virtual environments. Don't invent anything missing; list it.

You also need to add:
- A screen recording of the real app following the demo script
- The portal's PPT template, slide limit, video length and format rules, if any
- Your name, participant and registration ID
- Whether you want your own voice or captions

**Proposed PPT outline:** title; problem and user; solution; demo flow; architecture; observed vs inferred and refusal; recovery; Blind Spot Map; results vs baselines; user experience; impact and scalability; limitations, disclosures and links.

**Video plan:** an AI-assisted explainer (animated graphics and captions) combined with your **real** screen recording. Generated visuals must never stand in for the working demo or show invented results. The rules list fabricated demonstrations as grounds for possible disqualification. Disclose AI assistance.
