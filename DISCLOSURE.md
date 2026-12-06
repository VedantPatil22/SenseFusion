# Disclosure

This lists the significant third-party technologies, data, models and AI tools used in SenseFusion,
as the SNH '26 rules require. It is updated at each phase.

## Dataset
| Item | Detail |
|---|---|
| Name | MaFaulDa (Machinery Fault Database), Federal University of Rio de Janeiro (UFRJ) |
| Source | https://www02.smt.ufrj.br/~offshore/mfs/page_01.html (supplied by the participant; not provided by SpectoV) |
| Licence / terms | **None stated.** Checked 4 December 2026: the official index and data pages give a description, download links and a contact (Felipe M. L. Ribeiro, SMT/UFRJ), but no licence, terms of use, citation request or permission to redistribute. Treated as all rights reserved: the recordings and the trained models are not in this repository or any published file. Instead, `sensefusion.get_data` downloads the 196 recordings used from the official server onto the machine that runs the app, and the models are trained there. The hosted demo (Streamlit Community Cloud) does the same inside its own server on first start. It shows the site, including short signal excerpts and derived readings, to visitors; it does not offer the recordings or models for download. This public use was decided by the participant on 5 December 2026 without written permission from the maintainers, who state no terms. The source is credited on the site and here |
| Used | 196 of 1,951 recordings: 49 each of normal, imbalance, horizontal misalignment and vertical misalignment, spread across all severities and speeds. List: `data/subset_manifest.csv` (not committed) |
| Not used | Bearing-fault recordings (overhang, underhang) |

## Deviations from the build guide
- **Sampling rate 51.2 kHz, not 50 kHz.** Measured: at 50 kHz the tachometer speed of every recording
  reads 2.4% below the speed in its filename (= 50/51.2); at 51.2 kHz the median ratio over all 980
  windows is 1.0002. Windows are 50,000 samples (0.98 s), 5 per recording. The official page agrees in
  part: it lists the NI 9234 acquisition modules at 51.2 kHz, while its text says 50 kHz.
- **Split:** 26 train / 5 tuning / 9 calibration / 9 test whole recordings per class, instead of 60/10/15/15.
  Reason: class-conditional conformal sets at 90% need at least 9 calibration recordings per class.
  The normal class has only 49 recordings in the whole dataset. Each small split is also spread across
  speed and severity, so that no class's test set is faster or slower than another's.
- **Replay:** each 5-second recording is looped in the demo and labelled "looped", so that failure,
  three clean windows and recovery fit in one recording. Looping makes the history-based estimate look
  stronger than it would be on a real machine.

- **Extra failure type "Replay"** (not in the guide): replays an earlier healthy window. It is used to
  test the replay-spoofing check (docs/SECURITY_REVIEW.md S2).
- **History estimate:** uses the sensor's own last healthy reading for up to 4 windows. Lab recordings
  are steady, so it is more accurate here than it would be on a real machine (shown on the site).
- **Mystery failures** are drawn from failure types the system was measured to catch; mild
  microphone noise is excluded (stated on the site).
- **Design freeze and one test-set run:** the design was frozen at commit d6b0fd8 on 4 December 2026
  (hashes in `results/freeze.json`); the test set was then opened once (`results/test_runs.json`).
  No design change was made after seeing test results. Final numbers: `results/metrics.json`.
- **One weak result reported:** with vibration and sound working, filling the lost speed sensor
  with its training average scored 97.2% against our dedicated model's 92.2% on the test set.
- **Demo recordings:** after the final evaluation the demo replays the 36 held-out test recordings.
- **Sensor failures are simulated.** All failures shown are injected by software into recorded lab data;
  none are real sensor faults.

## Libraries (Python 3.12)
numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, scikit-learn 1.9.1, streamlit 1.68.0, plotly 7.2.0,
joblib 1.6.0, pyarrow (Parquet cache and fast CSV parsing, installed with pandas). Development:
pytest 9.2.0, pytest-cov 7.1.0, ruff 0.17.6; uv (Astral) to create the environment and the lock file.
Exact versions and SHA-256 hashes of everything: `requirements-lock.txt`.

## Fonts and UI
- Barlow and Barlow Semi Condensed (The Barlow Project Authors, Jeremy Tribby; SIL Open Font License
  1.1). Seven font files were downloaded from the Google Fonts repository on GitHub on 4 December 2026
  and are served by the app from `static/fonts/` with the licence (`static/fonts/OFL.txt`), so
  visitors' browsers never contact Google.
- Plotly (MIT) for charts; Streamlit (Apache 2.0) for the web app.
- Motion follows the published **Material Design motion principles** (Google): short, eased
  transitions that move only what changed. No design, CSS or animation code was copied from
  Material Design or any website; all animations (CSS keyframes, the Home pipeline SVG) are
  written for this project.

## Models
No pretrained models are used. All models (random forests) are trained in this project on the
data above. The guide's optional unfamiliar-input check (isolation forests) was **not built**: the
decision rule accepts an "unfamiliar" flag, but nothing sets it. Unusual readings are still caught
per sensor by the health checks' `typical` test.

## AI tools
- **Claude Code** (Anthropic, model Claude Opus 5.5), used for planning, code, tests and documentation
  under the participant's direction. The participant reviews each phase.
- Planning chat with Claude before the build (design document `SENSEFUSION_BUILD_GUIDE.md`).
- **Demo video narration** is an AI-generated voice (Microsoft neural text-to-speech, voice
  en-US-AndrewNeural, through the open-source `edge-tts` package). The script was written with
  Claude Code and describes only what the site showed during the recording. The video is a real
  screen recording of the site, made with Playwright in Microsoft Edge and edited with ffmpeg; the
  cursor, action labels, highlights, captions and title cards are added on top and are not part of
  the site.
- **Slides** (PowerPoint) were built with Claude Code using the `pptxgenjs` library; all numbers
  come from `results/` and every app image is a real screenshot.

## Plugins, skills and helper tools
- **frontend-design** (Anthropic Claude Code skill), used in Phase 5 for the visual design plan
  (palette, type, layout). The design was then built by hand in Streamlit.
- **unslop** (Claude Code skill), used on 4 December 2026 to review the site's wording for
  repetitive or formulaic phrasing; edits were made by hand and checked.
- **Playwright** (browser automation, via a Claude Code plugin), used to take the screenshots in
  `docs/images/` and for checks in a real browser. Not part of the app.
- **Firecrawl** (web reading tool), used once to read the official MaFaulDa pages for their terms.
- **uv** (Astral), used to create the Python environment and the hashed lock file.
- **Streamlit Community Cloud** (Snowflake), free hosting for the public demo, deployed from the
  GitHub repository.
- Pillow (already installed with Streamlit) was used to crop the README screenshots.
