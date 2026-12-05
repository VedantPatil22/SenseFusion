# SenseFusion

**Know what you don't know.** A monitoring tool that keeps judging a rotating machine when its
sensors fail, and is clear about what it measured, what it guessed and what it can't tell.
Built for the SpectoV National Hackathon (SNH '26), AI track, problem SNH-AI-04.

> Working prototype. It replays recorded lab data (MaFaulDa) and lets you break the sensors on
> purpose. It is not connected to a real machine and is not a safety system.

**Open it in your browser: https://sensefusion-monitor.streamlit.app**
(free hosting: after a quiet spell the site may need a minute to wake up, and if its server was
restarted it sets itself up again, which takes about 20 to 30 minutes).

## See it without installing
The screenshots below are from the real site; the demo video is linked in the SNH '26 submission.
To run it on your own computer, see *Run it in one command* below. This repository does not
re-publish the MaFaulDa recordings (they carry no licence that allows it), so the setup downloads
the ones it needs from the official MaFaulDa server.

**A sensor fails.** Vibration is disconnected and SenseFusion is not told. It flags the sensor,
stops using it, estimates its readings in amber and answers *Cannot determine* rather than guess.

![Live Monitor with vibration lost](docs/images/vibration_lost_refusal.png)

**Observed, then inferred.** Solid blue while the sensor works; dashed amber with a range once it
is lost. Estimates are shown, never used to judge the machine.

![Trend from measured to estimated](docs/images/observed_then_inferred.png)

**Recovery.** A returning sensor must agree with the estimates for three clean seconds before it is
trusted again; trust changes only from real comparisons.

![Recovery and trust](docs/images/recovery_and_trust.png)

**Blind Spot Map.** Which machine conditions each set of working sensors can tell apart, measured on
held-out recordings. The outlined column follows the sensors working on the Live Monitor.

![Blind Spot Map](docs/images/blind_spot_map.png)

## Try it in two minutes
1. Start the app (see *Setup* and *Run* below) and open http://localhost:8501.
2. Click **Start the demo**. The Live Monitor plays a lab recording, one second at a time.
3. Press **Mystery failure**. One sensor breaks and nobody is told which. Watch SenseFusion find
   it, explain why, and change its verdict about the machine.
4. Open the **Evaluation view** at the bottom to check whether it was right, then press
   **Restore all sensors** and watch the sensor earn back trust over three seconds.

## What it does
A maintenance technician watches a machine through three sensors: vibration, sound and rotation speed.
When a sensor disconnects or gets noisy, SenseFusion:

1. detects the failure and stops using that sensor,
2. assesses the machine using only the sensors that still work,
3. estimates the missing sensor's key measurements with a range, labelled **Inferred**,
4. answers **Cannot determine** when the evidence is too weak, and suggests which sensor to restore,
5. checks its own estimates against the real readings when the sensor returns.

## What makes it different
- **Estimates cannot reach the verdict, by construction.** The fault classifier accepts only data
  marked as observed and raises an error on anything else (`FaultClassifier.predict_proba_observed`,
  tested in `test_classifier_only_ever_receives_observed_features`). The amber estimates are shown
  to the technician only.
- **"Cannot determine" has a measured error rate.** Candidate sets are calibrated to contain the
  true condition 90% of the time. With vibration lost, it refused in 85% of seconds on held-out
  recordings and gave a confident wrong answer in 4%.
- **The results were measured once.** Before the test recordings were opened, the decision code,
  the split and the trained models were frozen with SHA-256 hashes (commit `d6b0fd8`). The test set
  was then opened a single time, logged in `results/test_runs.json`, and any later change to the
  design locks it again.
- **The Blind Spot Map** shows, for each of the 7 possible sets of working sensors, which machine
  conditions it can still tell apart, so a technician knows what a failure costs before it happens.
- **A blind test you can run yourself:** *Mystery failure* breaks a random sensor without telling
  you or the system, and the Evaluation view reveals afterwards whether it found the right one.
- **The weak results are published with the strong ones.** With vibration and sound working,
  filling in the lost speed reading scored 97% against our 92%, and horizontal misalignment is
  singled out in only 56% of seconds. Both are on the *Proof & Limits* page.

## Built with
- **Python 3.12**, **scikit-learn** (random forests; split-conformal ranges and candidate sets),
  **NumPy**, **SciPy**, **pandas**
- **Streamlit** (web app) and **Plotly** (charts); fonts: Barlow (SIL Open Font License), self-hosted
- **pytest** and **ruff** for tests and linting
- **Data:** [MaFaulDa](https://www02.smt.ufrj.br/~offshore/mfs/page_01.html), Federal University
  of Rio de Janeiro: 196 of its 1,951 lab recordings
- **AI assistance:** Claude Code (Anthropic) was used for planning, code, tests and documentation,
  under the participant's direction. Details, with every library and tool, are in
  [DISCLOSURE.md](DISCLOSURE.md).

## Run it in one command
You need Python 3.12 and git. On Windows:
```powershell
git clone https://github.com/VedantPatil22/SenseFusion.git
cd SenseFusion
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --require-hashes -r requirements-lock.txt
.venv\Scripts\python -m sensefusion.prepare --run
```
On macOS or Linux, use `python3.12 -m venv .venv` and `.venv/bin/python` in the last two lines.

The first run downloads the 196 recordings it uses (about 1.3 GB) from the official MaFaulDa
server, checks each file's size, builds the features and trains the models. On our laptop that
took about 15 minutes (measured 5 December 2026); a slower connection takes longer. The site then
opens at http://localhost:8501. Later runs skip what is already done and start in seconds.

## Setup (Windows, Python 3.12)
Python 3.12 is required. If you use [uv](https://docs.astral.sh/uv/):
```powershell
uv venv --python 3.12 .venv
.venv\Scripts\python -m ensurepip
.venv\Scripts\python -m pip install -r requirements-dev.txt
```
Or with a Python 3.12 installed from python.org: `py -3.12 -m venv .venv`, then the same `pip install`.

To get exactly the tested environment, every package checked against its SHA-256 hash:
```powershell
.venv\Scripts\python -m pip install --require-hashes -r requirements-lock.txt
```

### Get the data
The recordings are not in this repository (no licence to re-publish them; see `DISCLOSURE.md`).
`python -m sensefusion.get_data` downloads exactly the 196 recordings used (about 1.3 GB) from the
official server and can be run again to resume. To download them by hand instead:
1. From the [official MaFaulDa page](https://www02.smt.ufrj.br/~offshore/mfs/page_01.html),
   download the **Normal**, **Imbalance**, **Horizontal Misalignment** and **Vertical
   Misalignment** archives (about 6 GB in total).
2. Extract them into `data/`, so that paths such as `data/normal/12.288.csv` and
   `data/imbalance/10g/13.9264.csv` exist.
3. Check: `.venv\Scripts\python -m sensefusion.check_data`. It confirms that the 196 recordings
   listed in `sensefusion/resources/data_subset.csv` are present with their original sizes, says
   what is missing if not, and then lets the integration tests run.

## Run
Step by step (`sensefusion.prepare` runs the first two for you):
```powershell
.venv\Scripts\python -m sensefusion.dataset                   # build feature table (~35 s)
.venv\Scripts\python -m sensefusion.train                     # classifiers, health, estimators, calibration (~3 min)
.venv\Scripts\python -m streamlit run app.py                  # the app
```
Optional, to reproduce the reported results and checks (the results are already in `results/`):
```powershell
.venv\Scripts\python -m sensefusion.evaluate                  # scores, baselines, detection, coverage (~4 min)
powershell -ExecutionPolicy Bypass -File scripts\check.ps1   # lint, format, tests, coverage
```

## Documentation
| Document | Contents |
|---|---|
| [Demo guide](docs/DEMO_GUIDE.md) | How to run and use the website, every block on every page explained in plain words |
| [Product plan](docs/PRODUCT_PLAN.md) | Problem, user, features by milestone, success measures, judging map |
| [Design](docs/DESIGN.md) | UX principles, Observed / Inferred / Unknown visual language, pages |
| [Architecture](docs/ARCHITECTURE.md) | Pipeline, modules, internal API, storage, API, authentication, agents, MCP, integrations |
| [Implementation plan](docs/IMPLEMENTATION_PLAN.md) | Step-by-step phases and progress |
| [Testing and debugging](docs/TESTING.md) | Unit, integration, TDD, required tests, debugging guide |
| [Security review](docs/SECURITY_REVIEW.md) | Findings from attacking the design, and how each was fixed or why not |
| [Disclosure](DISCLOSURE.md) | Dataset, libraries, AI tools, deviations from the guide |

## Status
- [x] Phase 0: environment, layout, tests, docs, git
- [x] Phase 1: data loading, splits, features (980 windows × 63 features)
- [x] Phase 2: 7 classifiers and baselines (tuning results in the implementation plan)
- [x] Phase 3: failure injection, health checks, cross-sensor estimates
- [x] Phase 4: ranges, fault sets, "Cannot determine", consistency check, recovery, engine
- [x] Phase 5: all six pages (Home, Live Monitor, Inside the Estimate, Recovery & Trust, Blind Spot Map, Proof & Limits)
- [x] First-time-user pass: Simulator panel, Mystery failure, guide strip, glossary; history estimate
- [x] Phase 6: design frozen at commit d6b0fd8, test set run once (`results/metrics.json`)
- [x] Phase 7: hashed lock file, clean-clone rebuild passes every check, self-hosted fonts, demo
      guide, final review (random-action testing, security probes, first-time-judge pass)
- [x] Public demo: https://sensefusion-monitor.streamlit.app (downloads the data from the official
      server on start; nothing re-published), with a welcome window and a Help & Guide page

## Results on held-out test data
Measured once on 36 recordings the system never trained, tuned or calibrated on, after the design was
frozen. Full tables, including the weak results, are on the *Proof & Limits* page.

| | Result |
|---|---|
| All three sensors | 97% balanced accuracy; 35 of 36 recordings right; 4% of seconds confidently wrong |
| Vibration lost | Sound and speed rarely single out the fault, so it mostly answers *Cannot determine* |
| Speed alone | 23%, about the same as guessing: the lab's speed settings don't give the answer away |
| Broken sensor detection | 100% for every failure type on vibration and speed; noisy microphone 100% at medium and strong noise, 5% when mild |
| Weak spot | Horizontal misalignment: singled out in 56% of seconds |
| One honest loss | With vibration and sound working, filling in the lost speed reading scored 97% against our 92% |
