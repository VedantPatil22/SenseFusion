# Architecture

## Pipeline
```mermaid
flowchart LR
    A[Recorded CSV<br/>data/] --> B[Replay<br/>~1 s windows, looped]
    B --> C[Failure injector<br/>copy of signal]
    C --> D[Health checks<br/>OK / Degraded / Missing]
    D -->|healthy sensors only| E[Features per modality<br/>OBSERVED]
    E --> F[Unfamiliar-input check]
    F --> G[Fault classifier<br/>model for this sensor set]
    G --> H[Conformal fault set]
    H --> I[Decision rules<br/>Likely X / Cannot determine]
    E --> J[Reconstructor<br/>cross-sensor or history]
    J --> K[INFERRED features<br/>+ conformal ranges]
    K -. display only, never evidence .-> I
    D -->|sensor returns| L[Recovery check<br/>estimate vs real]
    L --> M[Trust + range update]
```

The hard rule: **inferred features only flow to the screen, never into the classifier.** The type system
and tests enforce this (see the internal API below).

## Modules (`sensefusion/`)
| Module | Responsibility | Phase |
|---|---|---|
| `config.py` | Paths, constants, channel-to-modality map, split sizes | 0 |
| `data.py` | Load and validate recordings, make and load the split file, cut windows | 1 |
| `features.py` | Per-modality features; each modality reads only its own channels | 1 |
| `dataset.py` | Build and cache the window-level feature table | 1 |
| `failures.py` | Disconnect, Noise, Stuck, Packet loss, Restore on a copy | 3 |
| `health.py` | Status, checks and quality score; thresholds learned from train + tuning | 3 |
| `types.py` | Provenance types: `ObservedFeatures` (evidence), `InferredFeatures` (display only), `SensorStatus`, `HealthReport` | 2-3 |
| `artifacts.py` | Save and load trained files with a SHA-256 manifest (SECURITY_REVIEW S3) | 3 |
| `models.py` | 7 random-forest classifiers, one per sensor combination; grouped-CV hyperparameters; save and load | 2 |
| `train.py` | Command line: `python -m sensefusion.train [--only classifiers health reconstruct]` | 2-3 |
| `reconstruct.py` | Cross-sensor regressors (9) and history estimator; estimator choice on tuning data | 3 / M2 |
| `uncertainty.py` | Split-conformal ranges and class-conditional fault sets; `fit_calibration` | 4 |
| `consistency.py` | Cross-sensor consistency check: single-source judges, informative judges only, single-fault rule | 4 |
| `decision.py` | Decision rules, evidence level, next action, suggested sensor | 4 |
| `recovery.py` | Clean-window counter, estimate vs actual, trust and range update | 4 |
| `engine.py` | One object that runs a window through the whole pipeline | 4 |
| `replay.py` | Demo replay session: recording choice, looping, injected failures, event log; keeps the true label and hidden signal apart from the engine | 5 |
| `views/` | Pages: home, live_monitor, estimate, recovery, blind_spot, proof | 5 |
| `ui.py` | Streamlit helpers: style tokens, cached read-only models, per-viewer session, formatting | 5 |
| `evaluate.py` | Baselines and full evaluation; writes `results/metrics.json` | 2 / 6 |

`app.py`, `views/` (pages) and `sensefusion/ui.py` contain UI only and call `engine.py`; they never compute features or decisions.

## Internal API (the contract between modules)
There is no HTTP API (see "API" below). The Python API is the contract and is what the tests target.

```python
class Provenance(Enum):
    OBSERVED | INFERRED | UNKNOWN


class SensorStatus(Enum):
    OK | DEGRADED | MISSING


@dataclass(frozen=True)
class ObservedFeatures:  # only type the classifier accepts
    modality: str
    values: Mapping[str, float]


@dataclass(frozen=True)
class InferredFeatures:  # display only
    modality: str
    values: Mapping[str, float]
    lower: Mapping[str, float]
    upper: Mapping[str, float]
    estimator: Literal["cross-sensor", "history"]
    sources: tuple[str, ...]
    history_age_s: float | None
    label: Literal["Estimate usable", "Verify manually", "Unknown"]


@dataclass(frozen=True)
class HealthReport:
    modality: str
    status: SensorStatus
    checks: Mapping[str, bool]
    quality: float  # quality score, not a probability


@dataclass(frozen=True)
class Decision:
    outcome: str  # "Likely imbalance" | "Cannot determine"
    candidates: tuple[str, ...]
    evidence: str
    next_action: str
    suggested_sensor: str | None


class Engine:
    def step(self, window: Mapping[str, np.ndarray | None]) -> StepResult: ...
    def reset(self) -> None: ...
```
The window passed to `Engine.step` is the **after-failure** signal. The hidden original signal and the
true label never enter `Engine`; the Evaluation view reads them directly from the replay.

## Data storage ("Database")
**Decision: no database.** Everything is either read-only input or a file artifact. Session state lives
in memory per viewer.

| Data | Where | Format | In git? |
|---|---|---|---|
| Raw recordings | `data/` | CSV (MaFaulDa) | No (licence, size) |
| List of recordings used | `sensefusion/resources/data_subset.csv` | CSV, paths and sizes only | Yes |
| Split assignment | `sensefusion/resources/splits.csv` | CSV, path to split | Yes |
| Window feature cache | `artifacts/cache/features.parquet` | Parquet | No (regenerable) |
| Models and thresholds | `artifacts/` | joblib + JSON, with hashes | Only after licence check |
| Evaluation results | `results/metrics.json` | JSON with provenance | Yes |
| Live session (trust, history, log) | `st.session_state` | Python objects | Never persisted |

Why: a single-viewer replay demo needs no shared writes. A database would add hosting cost, a login
need and attack surface without improving any judged capability. **In a real deployment** the window
stream would go to a time-series store (for example TimescaleDB or InfluxDB) and trust state would be
persisted per machine and sensor.

## API
**Decision: no network API in the prototype.** The Streamlit app calls the engine in-process.
The `Engine.step` contract above is designed so a thin HTTP wrapper (for example FastAPI
`POST /assess` taking a window, returning `StepResult` as JSON) could be added without changing the
engine. It is listed as a possible M3 extra only if all must-haves are done.

## Authentication
**Decision: none in the prototype.** The app shows public lab data, stores no personal data and
controls no machine, and the guide puts login out of scope. Consequences and mitigations are tracked in
`SECURITY_REVIEW.md` (S7 availability, S8 session isolation). If deployed, Streamlit Community Cloud
can restrict the app to invited viewers. A real deployment would put the app behind the plant's
single sign-on and role-based access (technician read-only; engineer can reset trust).

## Agents
**Decision: no AI agents or LLMs inside the product** (guide: LLM features out of scope). The
"adaptive" behaviour is deterministic: the engine picks the model and estimator that match the
healthy sensors. Development uses Claude Code as an AI coding assistant, disclosed in
`DISCLOSURE.md`.

## MCP connection
**Decision: none in the product.** No Model Context Protocol server or client is part of SenseFusion.
A possible future extension is an MCP server exposing a read-only `assess_machine` tool, so an
assistant could query machine status with provenance labels intact. It is not built because it would be
an LLM feature (out of scope).

## Integrations
**Decision: none live.** Input is recorded CSV replay. The data loader is the single place that knows
the file format, so a future live source (MQTT, OPC UA, a historian export) would add one adapter that
yields windows in the same shape. Adding a modality is a config change plus features, but note the
model count grows as 2^N − 1 with N modalities (guide §7).

## Performance budget
Models are trained offline (`python -m sensefusion...`) and loaded once with `st.cache_resource`.
Target: under 100 ms per window for health checks, features and inference on a laptop; measured and
shown on the Live Monitor.
