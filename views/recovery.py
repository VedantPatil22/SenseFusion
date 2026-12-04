"""Page 4: Recovery & Trust. Numbers change only from real comparisons after a sensor returns."""

import pandas as pd
import streamlit as st

from sensefusion import config, recovery, ui

st.title("Recovery & Trust")

session = ui.get_session()
if session is None:
    ui.models_missing_message()
    st.stop()

tracker = session.engine.tracker
calib = session.engine.calibration
st.markdown(
    "When a missing sensor returns, SenseFusion does not trust it at once. It waits for "
    f"{recovery.REQUIRED_CLEAN} clean seconds in a row, compares each with the estimate made from "
    "the *other* sensors, and only then switches back to measured values. A sensor that returns "
    "still faulty restarts the count and changes nothing."
)


def _reset() -> None:
    session.reset()
    for m in config.MODALITIES:
        st.session_state[f"fail_{m}"] = "Healthy"
    session.advance()


st.button("Reset session", on_click=_reset, help="Clears trust, adapted ranges and the log")

if not tracker.log and not any(tracker.is_recovering(m) for m in config.MODALITIES):
    st.info(
        "Nothing has come back yet, so there is nothing to check. To see a recovery: on Live "
        "Monitor, break a sensor in the Simulator, press Step once or twice, then set it back to "
        "Healthy and come back here."
    )
    st.page_link(
        "views/live_monitor.py", label="Go to Live Monitor", icon=":material/monitor_heart:"
    )
    st.stop()

st.subheader("Returning sensors")
recovering = [m for m in config.MODALITIES if tracker.is_recovering(m)]
if not recovering:
    st.caption(
        "No sensor is waiting to be trusted again. To see recovery: on Live Monitor, "
        "disconnect a sensor, step once or twice, then set it back to Healthy."
    )
for m in recovering:
    p = tracker.progress(m)
    st.progress(
        p / recovery.REQUIRED_CLEAN,
        text=f"{ui.SENSOR_NAME[m]}: {p} of {recovery.REQUIRED_CLEAN} clean seconds",
    )

st.subheader("Trust in each estimate")
table = tracker.trust_table()
if table:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Estimate of": ui.SENSOR_NAME[t["target"]],
                    "From": ", ".join(ui.SENSOR_NAME[s].lower() for s in t["sources"]),
                    "Inside range": f"{t['hits']} of {t['compared']}",
                    "Trust": round(t["trust"], 3),
                }
                for t in table
            ]
        ),
        hide_index=True,
    )
    st.caption(
        "Trust = (inside + 1) / (compared + 2): 0.50 with no evidence, rising only with "
        "real comparisons. A few comparisons do not prove the estimator improved."
    )
else:
    st.caption("No comparisons yet. Every estimate starts at trust 0.50 (no evidence either way).")

st.subheader("Range width after recalibration")
adapted = tracker.adapted()
if adapted:
    rows = []
    for a in adapted:
        errs = calib.feature_errors[(a["target"], a["sources"])]
        before = errs.half_width(a["feature"], 1 - a["alpha_before"])
        now = errs.half_width(a["feature"], 1 - a["alpha_now"])
        rows.append(
            {
                "Feature": ui.feature_label(a["feature"]),
                "Estimated from": ", ".join(ui.SENSOR_NAME[s].lower() for s in a["sources"]),
                "Level before": f"{1 - a['alpha_before']:.1%}",
                "Level now": f"{1 - a['alpha_now']:.1%}",
                "Half-width before": round(before, 4),
                "Half-width now": round(now, 4),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(
        "A miss widens the range a little and a hit narrows it slightly "
        "(alpha = alpha + 0.02 × (0.1 − miss)); widths "
        "come from the calibration errors at the new level, so a small change of level often "
        "leaves the width the same (only 36 calibration errors). The fault classifier is never "
        "retrained here."
    )
else:
    st.caption("No range has been adjusted yet.")

st.subheader("Recovery log")
if not tracker.log:
    st.caption("Empty: nothing has returned yet.")
for entry in reversed(tracker.log[-20:]):
    line = f"**{ui.SENSOR_NAME.get(entry['sensor'], entry['sensor'])}**: {entry['event']}"
    if "trust_after" in entry:
        line += (
            f" (inside range {entry['inside']} of {entry['compared']}; trust "
            f"{entry['trust_before']:.3f} → {entry['trust_after']:.3f})"
        )
    st.markdown(line)
    comps = entry.get("comparisons") or []
    if comps:
        with st.expander("Estimate vs actual for this second"):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Feature": ui.feature_label(c["feature"]),
                            "Estimate": c["estimate"],
                            "Actual (returned sensor)": c["actual"],
                            "Error": round(c["error"], 4),
                            "Inside range": "yes" if c["inside"] else "no",
                        }
                        for c in comps
                    ]
                ),
                hide_index=True,
            )
