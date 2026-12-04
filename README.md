# SenseFusion

**Know what you don't know.** A monitoring tool that keeps judging a rotating machine when its
sensors fail, and is clear about what it measured, what it guessed and what it can't tell.
Built for the SpectoV National Hackathon (SNH '26), AI track, problem SNH-AI-04.

> Working prototype. It replays recorded lab data (MaFaulDa) and lets you break the sensors on
> purpose. It is not connected to a real machine and is not a safety system.

## Try it in two minutes
1. Start the app (see *Run* below) and open http://localhost:8501.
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

## Setup (Windows, Python 3.12)
Python 3.12 is required. If you use [uv](https://docs.astral.sh/uv/):
```powershell
uv venv --python 3.12 .venv
.venv\Scripts\python -m ensurepip
.venv\Scripts\python -m pip install -r requirements-dev.txt
```
Or with a Python 3.12 installed from python.org: `py -3.12 -m venv .venv`, then the same `pip install`.

Put the MaFaulDa subset in `data/` (source and terms in `DISCLOSURE.md`; the list of recordings used is
`sensefusion/resources/data_subset.csv`).

## Run
```powershell
.venv\Scripts\python -m sensefusion.dataset                   # build feature table (~20 s)
.venv\Scripts\python -m sensefusion.train                     # classifiers, health, estimators, calibration (~3 min)
.venv\Scripts\python -m sensefusion.evaluate                  # scores, baselines, detection, coverage (~4 min)
powershell -ExecutionPolicy Bypass -File scripts\check.ps1   # lint, format, tests, coverage
.venv\Scripts\python -m streamlit run app.py                  # the app
```

## Documentation
| Document | Contents |
|---|---|
| [Product plan](docs/PRODUCT_PLAN.md) | Problem, user, features by milestone, success measures, judging map |
| [Design](docs/DESIGN.md) | UX principles, Observed / Inferred / Unknown visual language, pages |
| [Architecture](docs/ARCHITECTURE.md) | Pipeline, modules, internal API, storage, API, authentication, agents, MCP, integrations |
| [Implementation plan](docs/IMPLEMENTATION_PLAN.md) | Step-by-step phases and progress |
| [Testing and debugging](docs/TESTING.md) | Unit, integration, TDD, required tests, debugging guide |
| [Security review](docs/SECURITY_REVIEW.md) | Findings from attacking the design (reported, fixes scheduled) |
| [Disclosure](DISCLOSURE.md) | Dataset, libraries, AI tools, deviations from the guide |

## Status
- [x] Phase 0: environment, layout, tests, docs, git
- [x] Phase 1: data loading, splits, features (980 windows × 63 features)
- [x] Phase 2: 7 classifiers and baselines (tuning results in the implementation plan)
- [x] Phase 3: failure injection, health checks, cross-sensor estimates
- [x] Phase 4: ranges, fault sets, "Cannot determine", consistency check, recovery, engine
- [x] Phase 5: all six pages (Home, Live Monitor, Inside the Estimate, Recovery & Trust, Blind Spot Map, Proof & Limits)
- [x] First-time-user pass: Simulator panel, Mystery failure, guide strip, glossary; history estimate
- [ ] Phases 6-7: test-set evaluation after the design freeze, deployment, handback
