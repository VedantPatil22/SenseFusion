# Testing and debugging

## How to run
```powershell
powershell -ExecutionPolicy Bypass -File scripts\check.ps1        # lint + format + all tests + coverage
powershell -ExecutionPolicy Bypass -File scripts\check.ps1 -Fast  # unit tests only
.venv\Scripts\python -m pytest tests\unit -q                       # one layer
.venv\Scripts\python -m pytest -k splits -q                        # one topic
```
Always use `.venv\Scripts\python`. The global `python` on this machine is 3.15 and has different packages.

## Layers
| Layer | Folder | What it covers | Rules |
|---|---|---|---|
| **Unit** | `tests/unit` | One function at a time: feature maths, split logic, health checks, conformal quantile, decision rules | Never reads `data/`, no network, fast. Inputs are small arrays built in the test; temporary files only via `tmp_path` |
| **Integration** | `tests/integration` | Modules together on the real data subset; the Streamlit app through `AppTest` | Auto-marked `integration`; data tests skip if `data/` is absent |
| **Evaluation** | `python -m sensefusion.evaluate` | Model quality on held-out test recordings | Not a pass/fail test; produces `results/metrics.json` |

Tests show the code does what the design says. They do **not** show the model is good; only the
held-out evaluation does.

### About synthetic signals in unit tests
Unit tests build tiny signals in code (for example a 10 Hz sine with known RMS) to check maths against
known answers. These arrays exist only inside the test, are never saved, and are never used for training,
tuning, calibration or evaluation. All model results come from MaFaulDa recordings only.

## Test-driven development (TDD)
Every module is built in this loop:
1. **Red:** write the test for the next behaviour and run it, so it fails for the expected reason.
2. **Green:** write the smallest code that passes.
3. **Refactor:** clean up with the tests still green; run `ruff`.

Phase reports show the red run and the green run, so the order can be checked.

## Required tests (guide §6) and where they live
| Required test | File | Status |
|---|---|---|
| No recording in two splits | `tests/unit/test_data.py`, `tests/integration/test_data_pipeline.py` | ✅ Phase 1 |
| A modality's features unaffected by changing another | `tests/unit/test_features.py` | ✅ Phase 1 |
| Classifier never receives inferred features | `tests/unit/test_models.py::test_classifier_rejects_inferred_features` | ✅ Phase 2 |
| Fitting only on train recordings | `tests/unit/test_models.py`, `tests/integration/test_trained_models.py` | ✅ Phase 2 |
| Detection is never told which failure was injected | `tests/unit/test_health.py::test_detector_is_never_told_which_failure_was_injected` | ✅ Phase 3 |
| Degraded sensors are excluded from inference | `tests/unit/test_health.py::test_some_lost_packets_degrade_the_sensor` | ✅ Phase 3 |
| Estimates are labelled Inferred; estimators refuse inferred inputs | `tests/unit/test_reconstruct.py` | ✅ Phase 3 |
| Hidden signal never reaches inference | `tests/unit/test_engine_contract.py` (the engine cannot receive it) | ✅ Phase 4 |
| Conformal quantile on a small known example | `tests/unit/test_uncertainty.py` (including the 9.000000000000002 float trap) | ✅ Phase 4 |
| No sensors gives Unknown / Cannot determine | `tests/unit/test_decision.py`, `tests/integration/test_engine.py` | ✅ Phase 4 |
| Faulty returned sensor does not update trust | `tests/unit/test_recovery.py`, `tests/integration/test_engine.py` | ✅ Phase 4 |
| Classifier only receives observed features in the live pipeline | `tests/integration/test_engine.py::test_classifier_only_ever_receives_observed_features` | ✅ Phase 4 |
| Each page loads | `tests/integration/test_app.py` | ✅ Phase 5 |
| Pages 3-5: empty states, inferred values, real recovery comparisons, map traced to results | `tests/integration/test_app.py` | ✅ Phase 5 |
| Blind Spot Map cells sum to 100% and the test split is refused | `tests/unit/test_blind_spot.py` | ✅ Phase 5 |
| History estimate: fills in, expires after 4 windows, survives loops, cleared by a new recording, chosen per feature | `tests/integration/test_engine.py` | ✅ |
| Mystery failure never revealed in selectors or log, and is found by the system | `tests/unit/test_replay.py`, `tests/integration/test_app.py` | ✅ |
| Guide strip suggestions | `tests/unit/test_hints.py` | ✅ |
| Controls change the real pipeline; viewers isolated | `tests/integration/test_app.py` | ✅ Phase 5 |
| The true condition never shown outside the Evaluation view | `tests/unit/test_replay.py`, `tests/integration/test_app.py` | ✅ Phase 5 |

## Debugging guide
| Symptom | Likely cause | How to check |
|---|---|---|
| `ModuleNotFoundError` | Wrong Python | `.venv\Scripts\python -c "import sys; print(sys.executable)"` |
| Integration tests skipped | `data/` subset missing or misplaced | `.venv\Scripts\python -m sensefusion.check_data` (says what is missing) |
| Feature values look shifted by about 2.4% | Wrong sampling rate | `tests/integration/test_data_pipeline.py::test_sampling_rate_matches_tachometer` |
| Accuracy suspiciously high | Leakage (same recording in two splits, or speed metadata used as a feature) | `pytest -k "split or leak"`; speed-only baseline in evaluation |
| `Can't get attribute 'FaultClassifier' on <module '__main__'>` | Models were saved by running `python -m sensefusion.models` | Train only with `python -m sensefusion.train`; `tests/integration/test_trained_models.py` catches it |
| Integration model tests skipped | Models not trained yet | `.venv\Scripts\python -m sensefusion.train` |
| Feature cache out of date | Code changed after the cache was built | Delete `artifacts\cache` and rebuild |
| `TypeError: ... accepts observed features only, got ObservedFeatures` | Old server process after code changes (fixed by `is_observed`; restart if anything similar appears) | Stop and restart `streamlit run app.py` |
| Sidebar lists raw file names and styling is missing | A folder named `pages/` makes Streamlit build an old-style multipage app | Keep page files in `views/` |
| Streamlit page error | Check the terminal running Streamlit | `.venv\Scripts\python -m streamlit run app.py --logger.level=debug` |
| Slow replay | Feature extraction per window | Timing panel on Live Monitor; `python -m cProfile` on `engine.step` |

## Fresh-environment check (Phase 7, 4 December 2026)
Run to show the project works from the repository alone, on a machine state nobody tuned:

1. `git clone` of commit 234492a into an empty folder; only `data/` linked in (it is never committed).
2. New Python 3.12 environment: `pip install --require-hashes -r requirements-lock.txt` (every package hash-checked).
3. `python -m sensefusion.dataset` (29 s) and `python -m sensefusion.train` (2 min 47 s): models rebuilt from scratch.
4. `ruff check .`: clean. `pytest`: all tests passed.
5. `python -m sensefusion.evaluate` (2 min 21 s): every development result file came out **identical** to the committed one (only line endings differed).
6. All six pages opened without an exception.

**Reproducibility, measured.** Retrained classifiers keep the same settings and cross-validation scores,
and give the same answer for all 980 windows. Their probabilities differ by at most 4×10⁻¹⁶
(floating-point rounding when the forest averages its trees in parallel), so the saved model files are
not byte-identical. The design freeze compares exact SHA-256 hashes, so it treats rebuilt models as a
change and keeps the test set locked. That is the intended, strict behaviour; the frozen models are the
ones in this repository's manifest.

## Final review before publishing (4 December 2026)
- **Random visitor actions (engine):** 1,400 random actions over two seeds (break, restore, mystery,
  change recording, reset, play), with the safety rules checked after every step: only OK sensors
  used as evidence, no sensor both used and inferred, verdict consistent with its candidates,
  estimates inside their ranges, a disconnected sensor never shown OK, every step under 1 s.
  **0 violations.** A seeded 150-action version is now a permanent test
  (`tests/integration/test_random_actions.py`).
- **Random clicks through the real pages:** 320 actions across all six pages: 0 page errors.
- **Targeted combinations:** these found one real crash. Disconnecting all three sensors and then
  opening Inside the Estimate failed, because with no sensor left there is no cross-sensor model to
  describe. Fixed, with a test. Also checked without error: switching the estimated sensor after
  choosing a trend reading; a mystery failure across a recording change and a reset; breaking a
  sensor again mid-recovery (it returns to Degraded and the count restarts at 1/3).
- **Server probes:** 8 path-traversal forms against the static file route (`..`, encoded `%2e`,
  `%2f`, backslashes, an absolute path) were all refused with 400, and no folder listing is shown.
  `.streamlit/`, `data/`, `artifacts/` and `results/` are not served: unknown paths return the
  app's start page.
- **Publishing check:** the 106 tracked files and the whole git history contain no recordings,
  models, secrets or personal email. Every commit uses the GitHub noreply address.

Debug with a failing test first: reproduce the bug as a test, then fix it, so it cannot return.
