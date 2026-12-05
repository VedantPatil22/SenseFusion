"""Shared Streamlit helpers: styling, cached models, per-viewer session, display formatting.

Session isolation (SECURITY_REVIEW S8): `st.cache_resource` holds only the loaded, read-only
artifacts. Everything that changes during a demo (engine state, trust, failures, event log) lives
in `st.session_state`, which is separate for every viewer.
"""

from __future__ import annotations

import html
import json
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sensefusion import (
    artifacts,
    config,
    data,
    dataset,
    engine,
    freeze,
    models,
    naive,
    replay,
    train,
)
from sensefusion import decision as sensefusion_decision
from sensefusion.types import InferredFeatures, ObservedFeatures
from sensefusion.ui_fonts import FONT_FACES

INK = "#1C2B34"
OBSERVED = "#1F5F8B"
INFERRED = "#A86B12"
UNKNOWN = "#8B959C"
NORMAL = "#2E6B47"
FAULT = "#A3362A"
REFUSE = "#3D3A8C"
PANEL = "#F7F9FA"

# The few readings shown first for each sensor; the full list is one click away.
KEY_FEATURES = {
    "vibration": [f"vibration.{c}.rms" for c in config.MODALITIES["vibration"]],
    "sound": ["sound.rms", "sound.centroid_hz", "sound.dominant_hz"],
    "speed": ["speed.rotation_hz"],
}
STATUS_ICON = {"OK": "✓", "Degraded": "⚠", "Missing": "✕"}
SENSOR_NAME = {"vibration": "Vibration", "sound": "Sound", "speed": "Rotation speed"}
CLASS_NAME = {
    "normal": "normal",
    "imbalance": "imbalance",
    "horizontal-misalignment": "horizontal misalignment",
    "vertical-misalignment": "vertical misalignment",
}

CSS = f"""
<style>
{FONT_FACES}
:root {{
  --ink: {INK}; --observed: {OBSERVED}; --inferred: {INFERRED}; --unknown: {UNKNOWN};
  --normal: {NORMAL}; --fault: {FAULT}; --refuse: {REFUSE}; --panel: {PANEL};
}}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button p, .stApp td,
.stApp th, .stMarkdown {{
  font-family: "Barlow", "Segoe UI", system-ui, sans-serif;
}}
/* Never override Streamlit's icon font (it renders icons from ligature text). */
[data-testid="stIconMaterial"], .material-symbols-rounded {{
  font-family: "Material Symbols Rounded" !important; }}
h1, h2, h3 {{ font-family: "Barlow", "Segoe UI", sans-serif; font-weight: 600; color: var(--ink);
  letter-spacing: -0.01em; }}
.sf-tag {{ border: 1px solid #C9D1D6; border-left: 14px solid var(--accent); background: #FFFFFF;
  padding: 1.1rem 1.4rem 1rem 1.4rem; margin: 0.2rem 0 1.2rem 0; position: relative; }}
.sf-tag::before {{ content: ""; position: absolute; left: -9px; top: 1.15rem; width: 4px; height: 4px;
  border-radius: 50%; background: #FFFFFF; box-shadow: 0 0 0 3px #FFFFFF; }}
.sf-tag .outcome {{ font-size: 2.1rem; font-weight: 700; line-height: 1.1; color: var(--accent); }}
.sf-tag .candidates {{ font-size: 1.15rem; color: var(--ink); margin-top: 0.2rem; }}
.sf-tag .explain {{ font-size: 1.08rem; color: var(--ink); margin-top: 0.35rem; max-width: 70ch; }}
.sf-tag .row {{ display: flex; flex-wrap: wrap; gap: 0.4rem 2.2rem; margin-top: 0.7rem;
  font-family: "Barlow Semi Condensed", sans-serif; font-size: 1.02rem; color: var(--ink); }}
.sf-tag .row b {{ font-weight: 600; }}
.sf-sensor {{ border: 1px solid #C9D1D6; background: var(--panel); padding: 0.75rem 0.9rem 0.4rem; }}
.sf-sensor .head {{ display: flex; justify-content: space-between; align-items: baseline;
  gap: 0.6rem; flex-wrap: wrap; }}
.sf-sensor .head > span:last-child {{ text-align: right; }}
.sf-sensor .name {{ font-size: 1.2rem; font-weight: 600; color: var(--ink); }}
.sf-status {{ font-weight: 600; font-size: 1.05rem; }}
.sf-status.ok {{ color: var(--normal); }} .sf-status.bad {{ color: var(--fault); }}
.sf-status.rec {{ color: var(--inferred); }}
.sf-meta {{ font-family: "Barlow Semi Condensed", sans-serif; color: #4A5961; font-size: 0.95rem; }}
.sf-prov {{ display: inline-block; padding: 0.05rem 0.5rem; font-weight: 600; font-size: 0.9rem;
  border: 2px solid currentColor; margin-top: 0.3rem; }}
.sf-prov.observed {{ color: var(--observed); border-style: solid; }}
.sf-prov.inferred {{ color: var(--inferred); border-style: dashed; }}
.sf-prov.unknown {{ color: var(--unknown); border-style: dotted; }}
/* Status bar pinned under Streamlit's header while the live section scrolls. */
[data-testid="stVerticalBlock"] > div:has(> div > div > .sf-statusbar),
[data-testid="stVerticalBlock"] > div:has(.sf-statusbar) {{ position: sticky; top: 3.6rem;
  z-index: 50; }}
.sf-statusbar {{ display: flex; flex-wrap: wrap; align-items: center; gap: 0.3rem 1.4rem;
  background: #FFFFFF; border: 1px solid #C9D1D6; border-left: 8px solid var(--accent);
  padding: 0.45rem 0.9rem; box-shadow: 0 2px 6px rgba(28, 43, 52, 0.08); font-size: 0.98rem; }}
.sf-statusbar .machine b {{ color: var(--accent); }}
.sf-statusbar.changed {{ animation: sf-rise var(--dur-m) var(--ease) both; }}
.sf-statusbar .sf-status {{ font-size: 0.95rem; }}
/* The project name in the sidebar's empty logo slot, above the page list. */
[data-testid="stLogoSpacer"]::before {{ content: "SenseFusion"; font-family: "Barlow", "Segoe UI",
  sans-serif; font-weight: 700; font-size: 1.45rem; letter-spacing: -0.01em; color: var(--ink);
  white-space: nowrap; line-height: 32px; padding-left: 0.15rem; }}
.sf-replay {{ font-size: 0.86rem; line-height: 1.35; color: #4A5961; padding: 0.2rem 0.1rem; }}
.sf-replay .dot {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%;
  background: var(--inferred); margin-right: 0.45rem; vertical-align: 1px; }}
.sf-guide {{ border-left: 6px solid var(--observed); background: #FFFFFF; padding: 0.6rem 1rem;
  margin: 0.2rem 0 0.6rem 0; font-size: 1.05rem; color: var(--ink); }}
.sf-section {{ font-size: 1.25rem; font-weight: 600; color: var(--ink); margin: 0.6rem 0 0.1rem 0; }}
.sf-section span {{ font-size: 0.95rem; font-weight: 400; color: #4A5961; }}
.sf-inferred {{ border: 1px dashed var(--inferred); background: #FFFDF8; padding: 0.2rem 0.8rem
  0.4rem; margin: 0.3rem 0 0.8rem 0; }}
.sf-inferred table {{ border-collapse: collapse; width: 100%; font-size: 0.97rem; }}
.sf-inferred th {{ font-weight: 600; color: #4A5961; font-size: 0.9rem; text-align: left;
  padding: 0.45rem 0.6rem; border-bottom: 1px solid #D9CBB3; }}
.sf-inferred td {{ padding: 0.4rem 0.6rem; border-bottom: 1px dashed #E6DCC8; text-align: left;
  vertical-align: middle; }}
.sf-inferred tr:last-child td {{ border-bottom: none; }}
.sf-inferred .num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap;
  width: 6.5rem; }}
.sf-inferred td:last-child {{ white-space: nowrap; color: #4A5961; }}
.sf-inferred td.val {{ color: var(--inferred); font-style: italic; font-weight: 600; }}
.sf-inferred td.unknown {{ color: var(--unknown); font-style: normal; }}
.sf-est-head {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.4rem 1.2rem;
  margin-top: 0.6rem; }}
.sf-est-head .who {{ font-size: 1.1rem; font-weight: 600; color: var(--ink); }}
.sf-est-head .meta {{ color: #4A5961; font-size: 0.95rem; }}
/* Motion (Material Design motion principles: short, eased, only what changed; own code). */
:root {{ --ease: cubic-bezier(0.2, 0, 0, 1); --dur-s: 250ms; --dur-m: 500ms; }}
@keyframes sf-rise {{ from {{ opacity: 0; transform: translateY(6px); }}
  to {{ opacity: 1; transform: none; }} }}
@keyframes sf-sweep {{ from {{ transform: scaleY(0); }} to {{ transform: scaleY(1); }} }}
@keyframes sf-pulse {{ 0% {{ box-shadow: 0 0 0 0 var(--pulse); }}
  100% {{ box-shadow: 0 0 0 12px transparent; }} }}
@keyframes sf-fill {{ from {{ transform: scaleX(0); }} to {{ transform: scaleX(1); }} }}
@keyframes sf-blink {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.25; }} }}
.sf-tag.changed::after {{ content: ""; position: absolute; left: -14px; top: 0; bottom: 0;
  width: 14px; background: var(--accent); transform-origin: top;
  animation: sf-sweep var(--dur-m) var(--ease) both; }}
.sf-tag.changed .outcome, .sf-tag.changed .candidates, .sf-tag.changed .explain {{
  animation: sf-rise var(--dur-m) var(--ease) both; }}
.sf-sensor.changed {{ animation: sf-pulse 900ms var(--ease) 1; }}
.sf-sensor.changed .sf-status {{ display: inline-block;
  animation: sf-rise var(--dur-s) var(--ease) both; }}
.sf-sensor.pulse-ok {{ --pulse: rgba(46, 107, 71, 0.55); }}
.sf-sensor.pulse-bad {{ --pulse: rgba(163, 54, 42, 0.55); }}
.sf-sensor.pulse-rec {{ --pulse: rgba(168, 107, 18, 0.55); }}
.sf-steps {{ display: inline-flex; gap: 3px; margin-left: 0.4rem; vertical-align: middle; }}
.sf-steps i {{ display: block; width: 22px; height: 7px; background: #D9DEE2; }}
.sf-steps i.on {{ background: var(--inferred); }}
.sf-steps i.new {{ transform-origin: left; animation: sf-fill 600ms var(--ease) both; }}
.sf-live {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%;
  background: var(--fault); margin-right: 0.35rem; animation: sf-blink 1.6s ease-in-out infinite; }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important;
  transition: none !important; }} }}
</style>
"""


def esc(text) -> str:
    return html.escape(str(text))


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_notices() -> None:
    # Guide section 4 / project rule 8: every page says it replays recorded data. "Not a safety
    # system" is stated in the Proof & Limits limitations (guide section 8).
    st.sidebar.markdown(
        '<div class="sf-replay"><span class="dot"></span>Replaying lab recordings (MaFaulDa). '
        "Failures are injected on purpose.</div>",
        unsafe_allow_html=True,
    )


@st.dialog("Welcome to SenseFusion", width="small")
def _welcome() -> None:
    st.markdown(
        "A lab machine, three sensors, and you decide which one breaks.\n\n"
        "1. **Live Monitor:** press **Step**. All three sensors work.\n"
        "2. Set **Vibration** to **Disconnect** and press Step three times. It is flagged, with "
        "the reason, and the verdict changes.\n"
        "3. **Inside the Estimate:** its lost readings, estimated with a range. The verdict does "
        "not use them.\n"
        "4. **Blind Spot Map:** what the remaining sensors can still tell apart.\n"
        "5. Set Vibration back to **Healthy** and press Step three times. It is trusted again.\n"
        "6. **Mystery failure** breaks a sensor in secret; the Evaluation view shows if it was "
        "found.\n"
        "7. **Proof & Limits:** the measured results and what it cannot do."
    )
    if st.button("Got it", type="primary", width="stretch"):
        st.rerun()


def show_welcome_once() -> None:
    """Shown from the Home page, once per visit; the Help & Guide page keeps the steps."""
    if st.session_state.get("welcomed"):
        return
    st.session_state["welcomed"] = True
    _welcome()


# --- models and session -----------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading the trained models (first visit only, a few seconds)")
def load_artifacts(code_generation: int):
    """Read-only models shared by all viewers, each checked against its manifest hash.

    `code_generation` is the identity of the current provenance class. When Streamlit reloads the
    project's modules after a file change, it changes, so the models are loaded again against the
    new classes instead of failing the observed-features type check.
    """
    files = (
        models.CLASSIFIERS_FILE,
        train.RECONSTRUCT_FILE,
        train.HEALTH_FILE,
        train.CALIBRATION_FILE,
    )
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"missing {missing}")
    return tuple(artifacts.load_artifact(f) for f in files)


def recordings_for_demo() -> list[dict]:
    speeds = data.load_subset().set_index("path")["speed_hz"]
    final_done = freeze.read_freeze() is not None and (config.RESULTS_DIR / "metrics.json").exists()
    recs = replay.demo_recordings(data.load_splits(), frozen=final_done)
    for i, r in enumerate(sorted(recs, key=lambda r: r["path"].rsplit("/", 1)[-1])):
        r["speed_hz"] = float(speeds[r["path"]])
        r["name"] = f"Recording {i + 1:02d}"
    return sorted(recs, key=lambda r: r["name"])


def get_session() -> replay.ReplaySession | None:
    """This viewer's replay session (created on first use), or None if models are missing."""
    if "replay" not in st.session_state:
        try:
            parts = load_artifacts(id(ObservedFeatures))
        except (FileNotFoundError, artifacts.ArtifactIntegrityError) as exc:
            st.session_state["load_error"] = str(exc)
            return None
        session = replay.ReplaySession(engine.Engine(*parts), recordings_for_demo())
        session.advance()  # show a first window instead of an empty screen
        st.session_state["replay"] = session
    return st.session_state["replay"]


def models_missing_message() -> None:
    st.error(
        "The trained models are not available, so the monitor cannot run. "
        "Build them with `python -m sensefusion.train`, then reload this page."
    )
    if st.session_state.get("load_error"):
        st.caption(st.session_state["load_error"])


@st.cache_resource(show_spinner=False)
def naive_means(code_generation: int):
    """Training averages for the "simpler system" comparison (computed once per server)."""
    return naive.train_means(dataset.load_feature_table())


def load_result(name: str) -> dict | None:
    path = config.RESULTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# --- formatting -------------------------------------------------------------------------------


def combo_label(name: str) -> str:
    """'vibration+sound' -> 'Vibration + sound'."""
    text = " + ".join(SENSOR_NAME[m].lower() for m in name.split("+"))
    return text[:1].upper() + text[1:]


def class_label(cls: str) -> str:
    return CLASS_NAME.get(cls, cls)


def outcome_label(outcome: str) -> str:
    for raw, nice in CLASS_NAME.items():
        outcome = outcome.replace(raw, nice)
    return outcome


# MaFaulDa names the two bearings "underhang" (between motor and rotor) and "overhang" (beyond the
# rotor). Visitors see plain names; the dataset names stay in the code and the docs.
BEARING = {"underhang": "inner bearing", "overhang": "outer bearing"}
BAND = {
    "band_0_200": "share of energy below 200 Hz",
    "band_200_1000": "share of energy 200 Hz-1 kHz",
    "band_1000_5000": "share of energy 1-5 kHz",
    "band_5000_25600": "share of energy above 5 kHz",
}


def channel_label(channel: str) -> str:
    """'underhang_radial' -> 'inner bearing, radial'."""
    position, direction = channel.split("_")
    label = f"{BEARING.get(position, position)}, {direction}"
    return label[:1].upper() + label[1:]


def feature_label(name: str) -> str:
    """'vibration.underhang_radial.rms' -> 'inner bearing, radial: vibration level (RMS)'."""
    parts = name.split(".")[1:]
    modality = name.split(".")[0]
    nice = {
        "rms": "vibration level (RMS)" if modality == "vibration" else "loudness (RMS)",
        "p2p": "peak to peak",
        "kurtosis": "spikiness (kurtosis)",
        "crest": "peak to average ratio",
        "dominant_hz": "strongest frequency (Hz)",
        "zcr_hz": "sign changes per second",
        "centroid_hz": "average pitch (Hz)",
        "rotation_hz": "rotation speed (Hz)",
    }
    last = parts[-1]
    last_nice = BAND.get(last) or nice.get(last, last)
    if len(parts) == 2:
        return f"{channel_label(parts[0])}: {last_nice}"
    modality = name.split(".")[0]
    if modality == "speed":
        return "Rotation speed (Hz)"
    return f"{SENSOR_NAME.get(modality, modality)}: {last_nice}"


def decision_banner(decision, timing_ms: float | None = None, changed: bool = False) -> None:
    outcome = outcome_label(decision.outcome)
    if outcome.startswith("Cannot"):
        accent = REFUSE
        cands = ", ".join(class_label(c) for c in decision.candidates)
        sub = f"Candidates: {cands}" if cands else "No candidate the evidence supports"
    elif "normal" in outcome:
        accent, sub = NORMAL, ""
    else:
        accent, sub = FAULT, ""
    why = sensefusion_decision.explain(decision.outcome, decision.candidates)
    st.markdown(
        f'<div class="sf-tag{" changed" if changed else ""}" style="--accent:{accent}" '
        'role="status" aria-live="polite">'
        f'<div class="outcome">{esc(outcome)}</div>'
        + (f'<div class="candidates">{esc(sub)}</div>' if sub else "")
        + (f'<div class="explain">{esc(why)}</div>' if why else "")
        + '<div class="row">'
        f"<span><b>Evidence</b> {esc(decision.evidence)}</span>"
        f"<span><b>Next action</b> {esc(decision.next_action)}</span>"
        + (f"<span><b>Processing</b> {timing_ms:.0f} ms</span>" if timing_ms else "")
        + "</div></div>",
        unsafe_allow_html=True,
    )


def status_bar(result, changed: bool = False) -> None:
    """A slim bar pinned under the page header: the verdict and every sensor's state, so a change
    is visible without scrolling to the panels."""
    outcome = outcome_label(result.decision.outcome)
    if outcome.startswith("Cannot"):
        accent = REFUSE
    elif "normal" in outcome:
        accent = NORMAL
    else:
        accent = FAULT
    items = "".join(
        f'<div class="item">{esc(SENSOR_NAME[m])} {status_html(s)}</div>'
        for m, s in result.status.items()
    )
    st.markdown(
        f'<div class="sf-statusbar{" changed" if changed else ""}" style="--accent:{accent}">'
        f'<div class="item machine">Machine: <b>{esc(outcome)}</b></div>{items}</div></div>',
        unsafe_allow_html=True,
    )


def status_html(status: str) -> str:
    if status == "OK":
        cls, icon = "ok", "✓"
    elif status.startswith("Recovering"):
        cls, icon = "rec", "↻"
    else:
        cls, icon = "bad", STATUS_ICON.get(status, "⚠")
    return f'<span class="sf-status {cls}">{icon} {esc(status)}</span>'


def pulse_class(status: str) -> str:
    """Colour of the one-shot pulse when a sensor's status changes."""
    if status == "OK":
        return "pulse-ok"
    return "pulse-rec" if status.startswith("Recovering") else "pulse-bad"


def recovery_steps_html(status: str, changed: bool) -> str:
    """Three segments filling 1/3 -> 3/3 while a returned sensor is checked; the newest animates."""
    if not status.startswith("Recovering"):
        return ""
    done, total = (int(x) for x in status.split()[-1].split("/"))
    cells = []
    for i in range(1, total + 1):
        cls = "on" if i <= done else ""
        if i == done and changed:
            cls += " new"
        cells.append(f'<i class="{cls.strip()}"></i>')
    return f'<span class="sf-steps" aria-hidden="true">{"".join(cells)}</span>'


PROVENANCE_HELP = {
    "observed": "Measured by a healthy sensor and used as evidence.",
    "inferred": "Estimated from other sensors or the sensor's last healthy reading. Shown for "
    "information only; never used as evidence.",
    "unknown": "No usable measurement and no estimate.",
}


def provenance_html(kind: str) -> str:
    text = {"observed": "● Observed", "inferred": "◐ Inferred", "unknown": "○ Unknown"}[kind]
    return f'<span class="sf-prov {kind}" title="{esc(PROVENANCE_HELP[kind])}">{text}</span>'


def signal_figure(received, original_channel: int, excluded: bool, title: str) -> go.Figure:
    """First 0.1 s of the received signal. Nothing received: an empty gap, never a fake trace."""
    fig = go.Figure()
    n = int(0.1 * config.SAMPLE_RATE_HZ)
    if received is None:
        fig.add_annotation(
            text="No data received",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"color": UNKNOWN, "size": 15},
        )
    else:
        y = received[:n, original_channel]
        t = [i / config.SAMPLE_RATE_HZ * 1000 for i in range(len(y))][::4]
        y = y[::4]
        fig.add_trace(
            go.Scattergl(
                x=t,
                y=y,
                mode="lines",
                hoverinfo="skip",
                line={
                    "color": UNKNOWN if excluded else OBSERVED,
                    "width": 1.2,
                    "dash": "dot" if excluded else "solid",
                },
            )
        )
        if excluded:
            fig.add_annotation(
                text="Received, excluded from the decision",
                x=0.02,
                y=0.98,
                xref="paper",
                yref="paper",
                showarrow=False,
                xanchor="left",
                font={"color": FAULT, "size": 12},
            )
    if received is None:
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
    fig.update_layout(
        height=150,
        margin={"l": 8, "r": 8, "t": 22, "b": 8},
        showlegend=False,
        title={"text": title, "font": {"size": 12, "color": "#4A5961"}, "x": 0.01},
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        xaxis={"showgrid": False, "title": None, "ticksuffix": " ms", "tickfont": {"size": 10}},
        yaxis={
            "showgrid": True,
            "gridcolor": "#DDE3E7",
            "zeroline": False,
            "tickfont": {"size": 10},
        },
    )
    return fig


def estimate_source(est: InferredFeatures) -> str:
    """Plain words for where an estimate came from."""
    age = f"{est.history_age_s:.1f} s ago" if est.history_age_s is not None else ""
    others = ", ".join(SENSOR_NAME[s].lower() for s in est.sources)
    if est.estimator == "history":
        return f"its own last healthy reading, {age}"
    if est.estimator == "mixed":
        return f"{others} and its own last healthy reading ({age})"
    return others or "—"


def row_numbers(*values: float) -> tuple[str, ...]:
    """Format numbers that sit in one table row with the same number of decimals: three
    significant digits judged by the largest value, never fewer than one decimal."""
    largest = max((abs(v) for v in values if math.isfinite(v)), default=0.0)
    decimals = 1 if largest == 0 else max(1, 2 - math.floor(math.log10(largest)))
    return tuple(f"{v:.{decimals}f}" for v in values)


def inferred_table(est: InferredFeatures, names: list[str]) -> str:
    """Estimated readings: label, estimate, likely range (low and high) and what it is based on.
    Numbers are right-aligned with equal decimals per row so they can be compared at a glance."""
    rows = []
    for n in names:
        v = est.values.get(n, math.nan)
        lo, hi = est.lower.get(n), est.upper.get(n)
        if n in est.unknown_features or not math.isfinite(v):
            cells = '<td class="num unknown">unknown</td><td class="num"></td><td class="num"></td>'
            src = "not enough information"
        else:
            if lo is not None and hi is not None:
                val, low, high = row_numbers(v, lo, hi)
            else:
                (val,), low, high = row_numbers(v), "", ""
            cells = (
                f'<td class="num val">≈ {esc(val)}</td><td class="num">{esc(low)}</td>'
                f'<td class="num">{esc(high)}</td>'
            )
            src = (
                "its last reading"
                if est.feature_estimator.get(n) == "history"
                else ("other sensors")
            )
        rows.append(f"<tr><td>{esc(feature_label(n))}</td>{cells}<td>{esc(src)}</td></tr>")
    return (
        '<div class="sf-inferred"><table><thead><tr><th>Reading</th><th class="num">Estimate</th>'
        '<th class="num">Likely low</th><th class="num">Likely high</th><th>Based on</th></tr>'
        "</thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def results_frame(rows: dict, columns: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {label: r.get(key) for key, label in columns.items()} | {"": name}
            for name, r in rows.items()
        ]
    ).set_index("")
