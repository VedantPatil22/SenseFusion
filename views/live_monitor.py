"""Page 2: Live Monitor. Every control here changes the real pipeline.

Layout, top to bottom: replay controls; how to read the screen; the Simulator (what you do to the
sensors, never told to the system); the next-step guide; what SenseFusion works out on its own.
"""

import streamlit as st

from sensefusion import config, features, hints, models, naive, replay, ui
from sensefusion.failures import Failure, FailureKind

FAILURES = {
    "Healthy": FailureKind.NONE,
    "Disconnect": FailureKind.DISCONNECT,
    "Noise": FailureKind.NOISE,
    "Stuck": FailureKind.STUCK,
    "Packet loss": FailureKind.PACKET_LOSS,
}
DEFAULT_LEVEL = {FailureKind.NOISE: 1.0, FailureKind.PACKET_LOSS: 0.2}  # what a new slider shows
CHART_CHANNEL = {"vibration": 1, "sound": 0, "speed": 0}  # underhang radial, microphone, tachometer
CHART_TITLE = {
    "vibration": "Inner bearing vibration (radial), first 0.1 s of this second",
    "sound": "Microphone, first 0.1 s of this second",
    "speed": "Tachometer, one pulse per turn, first 0.1 s",
}
RELIABILITY = {
    "Estimate usable": "usable",
    "Verify manually": "check by hand before relying on it",
    "Unknown": "unknown",
}
KEY_FEATURES = ui.KEY_FEATURES

session = ui.get_session()
if session is None:
    ui.models_missing_message()
    st.stop()

st.title("Live Monitor")


# --- callbacks (full reruns) ------------------------------------------------------------------


def _toggle_play() -> None:
    session.pause() if session.playing else session.play()


def _step() -> None:
    session.pause()
    session.advance()


def _sync_selectors() -> None:
    """Show in the Simulator the failure that is really active. Streamlit forgets a page's widget
    values while another page is open, so this runs on every visit, before the widgets exist."""
    for m in config.MODALITIES:
        failure = session.failures[m]
        kind = failure.kind if not session.mystery else FailureKind.NONE
        st.session_state[f"fail_{m}"] = next(k for k, v in FAILURES.items() if v is kind)
        if kind in DEFAULT_LEVEL:
            st.session_state[f"level_{m}"] = failure.level


def _reset() -> None:
    session.reset()
    _sync_selectors()
    session.advance()


def _select() -> None:
    session.select(st.session_state["rec_select"])
    session.advance()


def _speed() -> None:
    session.set_speed(st.session_state["speed"] or 1)


def _apply_failure(m: str) -> None:
    kind = FAILURES[st.session_state[f"fail_{m}"]]
    if kind is FailureKind.NONE:
        session.restore(m)
        return
    if kind is session.failures[m].kind:  # the slider moved
        level = st.session_state.get(f"level_{m}", DEFAULT_LEVEL.get(kind, 1.0))
    else:  # a new failure type starts at the level its slider shows first
        level = DEFAULT_LEVEL.get(kind, 1.0)
    session.set_failure(m, Failure(kind, level))
    _sync_selectors()  # a newly shown slider starts at the level really applied


def _mystery() -> None:
    session.mystery_failure()
    st.session_state.pop("revealed", None)
    _sync_selectors()
    session.advance()


def _restore_all() -> None:
    session.restore_all()
    st.session_state.pop("revealed", None)
    _sync_selectors()


_sync_selectors()

# --- replay controls --------------------------------------------------------------------------

names = [f"{r['name']}, {r['speed_hz']:.1f} Hz" for r in session.recordings]
# Each control sized to its content, in a row that wraps on narrow screens instead of clipping.
controls = st.container(horizontal=True, vertical_alignment="bottom", gap="medium")
controls.selectbox(
    "Recording (never used to build the system)",
    range(len(names)),
    index=session.index,
    format_func=names.__getitem__,
    key="rec_select",
    on_change=_select,
    width=320,
)
controls.button(
    "Pause" if session.playing else "Play", on_click=_toggle_play, type="primary", width="content"
)
controls.button(
    "Step", on_click=_step, width="content", help="Play the next second of the recording"
)
controls.segmented_control(
    "Speed",
    replay.SPEEDS,
    default=1,
    format_func=lambda s: f"{s}×",
    key="speed",
    on_change=_speed,
    width="content",
)
controls.button(
    "Reset session",
    on_click=_reset,
    width="content",
    help="Clears trust, adapted ranges, history, failures and the event log",
)

with st.expander("How to read this screen"):
    st.markdown(
        "A lab recording of a rotating machine plays one second at a time, from three sensors: "
        "vibration, sound and rotation speed. Some recordings are of a healthy machine and some "
        "of a faulty one, and SenseFusion isn't told which. It answers two separate questions:\n\n"
        "1. **Machine assessment** (the coloured tag): what state is the *machine* in, how sure "
        "is it, and what should you do next?\n"
        "2. **Sensor health** (the three panels): can each *sensor* be trusted right now? "
        "Working sensors can still report a faulty machine.\n\n"
        "In the **Simulator** you play the real world: break a sensor, or press **Mystery "
        "failure**. SenseFusion never sees your choice, only the signals. The **Evaluation view** "
        "at the bottom of the page is the answer key."
    )
st.page_link(
    "views/guide.py",
    label="Words used on this screen, and what each failure does: Help & Guide",
    icon=":material/help:",
)

# --- simulator (drawn inside the live section, so the status bar above it stays current) ---


def simulator() -> None:
    with st.container(border=True):
        st.markdown(
            '<div class="sf-section">Simulator (you)<span>: break sensors here. SenseFusion is not '
            "told what you chose; it only sees the signals.</span></div>",
            unsafe_allow_html=True,
        )
        if session.mystery:
            st.warning(
                "A **mystery failure** is active: one sensor is broken, and neither you nor "
                "SenseFusion has been told which. Watch the panels below. The answer is in the "
                "Evaluation view at the bottom."
            )
        cols = st.columns(3)
        for col, m in zip(cols, config.MODALITIES, strict=True):
            with col:
                st.selectbox(
                    f"{ui.SENSOR_NAME[m]} sensor",
                    list(FAILURES),
                    key=f"fail_{m}",
                    on_change=_apply_failure,
                    args=(m,),
                    disabled=session.mystery is not None,
                )
                kind = FAILURES[st.session_state[f"fail_{m}"]]
                if kind is FailureKind.NOISE:
                    st.slider(
                        "Noise level (× signal spread)",
                        0.1,
                        3.0,
                        step=0.1,
                        key=f"level_{m}",
                        on_change=_apply_failure,
                        args=(m,),
                    )
                elif kind is FailureKind.PACKET_LOSS:
                    st.slider(
                        "Share of packets lost",
                        0.05,
                        0.9,
                        step=0.05,
                        key=f"level_{m}",
                        on_change=_apply_failure,
                        args=(m,),
                    )
        # Buttons sized to their labels, in a row that wraps, so they are never cut off.
        with st.container(horizontal=True):
            st.button(
                "Mystery failure",
                on_click=_mystery,
                width="content",
                help="Break one random sensor in a random way, without saying which",
            )
            st.button("Restore all sensors", on_click=_restore_all, width="content")
        st.caption(
            "Mystery failures are drawn from failure types SenseFusion was measured to catch "
            "(disconnect, noise, stuck, packet loss, replayed data). Mild microphone noise is left "
            "out because it is usually missed; try it yourself with the Sound selector and see "
            "Proof & Limits."
        )


# --- what the system works out (a fragment, so playback reruns only this part) ---------------


def sensor_panel(m: str, r) -> None:
    status = r.status[m]
    report = r.health[m]
    if m in r.usable:
        prov = ui.provenance_html("observed")
    elif m in r.inferred and r.inferred[m].label != "Unknown":
        prov = ui.provenance_html("inferred")
    else:
        prov = ui.provenance_html("unknown")
    reasons = [hints.reason_text(x) for x in r.reasons[m]]
    if status == "OK":
        # A working sensor: say so plainly; the score stays one hover away.
        quality = "All checks passed"
    elif report.checks.get("typical") is not None:
        quality = (
            f"Readings look {hints.quality_words(report.quality)} "
            f"(quality score {report.quality:.2f})"
        )
    else:
        quality = "Quality score not available"
    changed = m in session.changed  # animate only a sensor whose status just changed
    motion = f" changed {ui.pulse_class(status)}" if changed else ""
    st.markdown(
        f'<div class="sf-sensor{motion}"><div class="head">'
        f'<span class="name">{ui.SENSOR_NAME[m]}</span>'
        f"<span>{ui.status_html(status)}{ui.recovery_steps_html(status, changed)}</span>"
        f"</div>{prov}"
        f'<div class="sf-meta" title="Quality score {report.quality:.2f}: how normal the readings '
        f'look (1 = typical, 0 = far from normal). Not a probability.">{ui.esc(quality)}'
        + (f"<br>Why: {ui.esc('; '.join(reasons))}" if reasons and status != "OK" else "")
        + "</div></div>",
        unsafe_allow_html=True,
    )
    received = session.last_sent.get(m)
    st.plotly_chart(
        ui.signal_figure(received, CHART_CHANNEL[m], m not in r.usable, CHART_TITLE[m]),
        config={"displayModeBar": False},
        key=f"chart_{m}",
    )
    if m in r.inferred:
        st.caption("Its readings are estimated in the section below.")
    elif m not in r.usable:
        st.caption("No estimate: no healthy sensor and no recent reading to estimate it from.")


def simpler_system(r) -> None:
    """For comparison only: what a system that fills the lost sensor with training averages
    would say. Never used by SenseFusion; the numbers come from results/metrics.json."""
    full = tuple(config.MODALITIES)
    observed = {m: dict(o.values) for m, o in r.observed.items()}
    guess = naive.answer(session.engine.classifiers[full], observed, ui.naive_means(id(full)))
    final = ui.load_result("metrics.json")
    measured = ""
    if final and r.usable:
        b = final["classification"]["baselines"].get(models.combo_name(r.usable))
        if b:
            measured = (
                f" On {final['classification']['recordings']} held-out test recordings with "
                f"these sensors, it scored {b['mean_fill']:.0%} balanced accuracy, against "
                f"{b['remaining_sensors_model']:.0%} for SenseFusion's model (Proof & Limits)."
            )
    st.markdown(
        '<div class="sf-section">For comparison<span>: not used by SenseFusion</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"**A simpler system** would answer **{ui.class_label(guess.condition)}** (model "
        f"score {guess.score:.2f}). It fills the lost sensor's readings with training averages, "
        "keeps using the three-sensor model, and never flags a sensor or declines to answer."
        + measured
    )


def estimates_section(r) -> None:
    """Full-width estimates for every sensor that is not trusted right now."""
    if not r.inferred:
        return
    st.markdown(
        '<div class="sf-section">Estimated readings for sensors that are not trusted<span>: '
        "the machine assessment does not use them</span></div>",
        unsafe_allow_html=True,
    )
    for m, est in r.inferred.items():
        st.markdown(
            f'<div class="sf-est-head"><span class="who">{ui.SENSOR_NAME[m]}</span>'
            f"{ui.provenance_html('inferred' if est.label != 'Unknown' else 'unknown')}"
            f'<span class="meta">Based on {ui.esc(ui.estimate_source(est))}. '
            f"Reliability: {ui.esc(RELIABILITY[est.label])}.</span></div>",
            unsafe_allow_html=True,
        )
        st.markdown(ui.inferred_table(est, KEY_FEATURES[m]), unsafe_allow_html=True)
        if m == "vibration":
            with st.expander("All 54 estimated vibration readings"):
                st.markdown(
                    ui.inferred_table(est, features.feature_names(("vibration",))),
                    unsafe_allow_html=True,
                )


@st.fragment(run_every=session.interval_s if session.playing else None)
def monitor() -> None:
    was_playing = session.playing
    if session.playing:
        session.tick()
    if was_playing and not session.playing:
        st.rerun(scope="app")  # auto-paused: refresh the Play button
    r = session.last_result

    ui.status_bar(r, changed=session.verdict_changed)
    simulator()

    text, page = hints.next_step(r, mystery_active=session.mystery is not None)
    g1, g2 = st.columns([5, 1.3], vertical_alignment="center")
    g1.markdown(f'<div class="sf-guide">{ui.esc(text)}</div>', unsafe_allow_html=True)
    if page:
        g2.page_link(page, label="Open that page", icon=":material/arrow_forward:")

    st.markdown(
        '<div class="sf-section">Machine assessment<span>: what SenseFusion concludes about the '
        "machine, from the sensor signals alone</span></div>",
        unsafe_allow_html=True,
    )
    live = '<span class="sf-live" aria-hidden="true"></span>' if session.playing else ""
    state = "live replay" if session.playing else "paused"
    st.markdown(
        f'<div class="sf-meta">{live}{ui.esc(session.recording["name"])}, '
        f"{ui.esc(session.position)}, {state}. Each recording is about 5 seconds long and "
        "plays on a loop.</div>",
        unsafe_allow_html=True,
    )
    ui.decision_banner(r.decision, r.timing_ms, changed=session.verdict_changed)
    if len(r.usable) < len(config.MODALITIES):
        simpler_system(r)

    st.markdown(
        '<div class="sf-section">Sensor health<span>: whether each sensor can be trusted right '
        "now, and why</span></div>",
        unsafe_allow_html=True,
    )
    for col, m in zip(st.columns(3, gap="medium"), config.MODALITIES, strict=True):
        with col:
            sensor_panel(m, r)

    estimates_section(r)

    left, right = st.columns([1.1, 1], gap="large")
    with left:
        st.subheader("How it decided")
        sug = r.decision.suggested_sensor
        suggested = ui.SENSOR_NAME[sug].lower() if sug else "none"
        model = (
            f"built for {ui.combo_label(r.active_model).lower()}"
            if r.active_model
            else "none (no usable sensor)"
        )
        st.markdown(
            f"- **Sensors used as evidence:** "
            f"{', '.join(ui.SENSOR_NAME[m].lower() for m in r.usable) or 'none'}\n"
            f"- **Model in use:** {model}\n"
            f"- **Suggested sensor to restore:** {suggested}"
        )
        if r.probabilities:
            rows = [
                {
                    "Condition": ui.class_label(c),
                    "Model score": round(p, 3),
                    "Candidate": "yes" if c in r.decision.candidates else "",
                }
                for c, p in sorted(r.probabilities.items(), key=lambda kv: -kv[1])
            ]
            st.dataframe(
                rows,
                hide_index=True,
                column_config={
                    "Model score": st.column_config.ProgressColumn(
                        "Model score", min_value=0.0, max_value=1.0, format="%.2f"
                    )
                },
            )
            st.caption(
                "Model scores come from the working (observed) sensors only. A condition becomes a "
                "candidate when its score clears a threshold calibrated on held-out recordings."
            )
    with right:
        st.subheader("Event log")
        for e in reversed(session.events[-10:]):
            st.markdown(
                f"<div class='sf-meta'>{ui.esc(e['at'])}: {ui.esc(e['event'])}</div>",
                unsafe_allow_html=True,
            )

    with st.expander("Evaluation view (not used by the system)"):
        t = session.last_truth
        verdict = r.decision.outcome
        if verdict.startswith("Cannot"):
            check = "refused (no single answer)"
        elif t.label in verdict:
            check = "correct"
        else:
            check = "wrong"
        st.markdown(
            f"The system never sees this. True condition of this recording: "
            f"**{ui.class_label(t.label)}** ({t.severity}), file `{t.path}`, "
            f"window {t.window + 1}. Assessment above: **{check}**."
        )
        if session.mystery:
            if st.button("Reveal the mystery failure", key="reveal"):
                st.session_state["revealed"] = session.reveal_mystery()
            if st.session_state.get("revealed"):
                st.info(st.session_state["revealed"])
        broken = [m for m, f in session.failures.items() if f.kind is not FailureKind.NONE]
        for m in broken if not session.mystery or st.session_state.get("revealed") else []:
            st.plotly_chart(
                ui.signal_figure(
                    t.original[m],
                    CHART_CHANNEL[m],
                    False,
                    f"{ui.SENSOR_NAME[m]}: hidden original before the failure",
                ),
                config={"displayModeBar": False},
                key=f"hidden_{m}",
            )


monitor()
