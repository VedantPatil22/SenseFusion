"""Page 3: Inside the Estimate. Inferred values must never be mistaken for measurements."""

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sensefusion import config, features, ui, uncertainty

st.title("Inside the Estimate")
st.markdown(
    "When a sensor is broken or missing, SenseFusion still shows what its readings probably are, "
    "so the technician is not left blind. These are **estimates, never measurements**: they are "
    "marked ◐ Inferred, drawn in dashed amber with a range, and never used to judge the machine. "
    "This page shows each estimate, where it came from and how far to trust it."
)

session = ui.get_session()
if session is None:
    ui.models_missing_message()
    st.stop()

r = session.last_result
if not r.inferred:
    st.info("All sensors are healthy, so nothing is being estimated. Break one on Live Monitor.")
    st.page_link(
        "views/live_monitor.py", label="Go to Live Monitor", icon=":material/monitor_heart:"
    )
    st.stop()

choices = list(r.inferred)
m = (
    st.segmented_control(
        "Sensor being estimated",
        choices,
        default=choices[0],
        format_func=lambda s: ui.SENSOR_NAME[s],
        key="estimate_sensor",
    )
    or choices[0]
)
est = r.inferred[m]
key = (m, est.sources)
channels = ", ".join(ui.channel_label(c) if "_" in c else c for c in config.MODALITIES[m])
trust, compared = session.engine.tracker.trust(key)

st.markdown(
    f"{ui.provenance_html('inferred' if est.label != 'Unknown' else 'unknown')} "
    f"&nbsp; **{ui.SENSOR_NAME[m]} is {r.status[m].lower()}**: these values are estimates, not "
    "measurements.",
    unsafe_allow_html=True,
)
st.markdown(
    f"- **Estimated from:** {ui.estimate_source(est)}\n"
    f"- **Estimate label:** {est.label}\n"
    f"- **Trust from recoveries:** {trust:.2f} ({compared} real comparisons; 0.50 means no "
    "evidence yet)"
)
st.caption(
    "Two estimators compete feature by feature: a model that predicts this sensor from the healthy "
    "sensors, and the sensor's own last healthy reading (used up to "
    f"about {uncertainty.MAX_HISTORY_AGE} seconds old). The one with the smaller error on "
    "held-out recordings at this gap wins. "
    f"{len(est.unknown_features)} of {len(est.values)} features are unknown: neither could beat "
    "simply guessing the training average. Note: each lab recording is steady for its 4.9 s, so "
    "the last reading looks better here than it would on a real machine that changes."
)

st.subheader("Key estimated readings")
names = features.feature_names((m,))
st.markdown(ui.inferred_table(est, ui.KEY_FEATURES[m]), unsafe_allow_html=True)
if len(names) > len(ui.KEY_FEATURES[m]):
    with st.expander(f"All {len(names)} estimated readings for this sensor"):
        st.markdown(ui.inferred_table(est, names), unsafe_allow_html=True)
st.caption(
    "Ranges target 90% coverage per feature, calibrated on held-out recordings; measured "
    "coverage is on Proof & Limits. They are per-feature ranges, not a joint guarantee."
)

st.subheader("Trend: measured, then estimated")
known = [n for n in names if n not in est.unknown_features]
feature = st.selectbox("Feature", known or names, format_func=ui.feature_label, key="trend_f")
rows = []
for h in session.history:
    obs = h["observed"].get(m, {}).get(feature)
    inf = h["inferred"].get(m, {}).get(feature)
    rows.append(
        {
            "step": h["step"],
            "observed": obs if obs is not None and math.isfinite(obs) else None,
            "inferred": inf if inf is not None and math.isfinite(inf) else None,
            "lower": h.get("inferred_lower", {}).get(m, {}).get(feature),
            "upper": h.get("inferred_upper", {}).get(m, {}).get(feature),
        }
    )
trend = pd.DataFrame(rows)
fig = go.Figure()
if not trend.empty:
    band = trend.dropna(subset=["lower", "upper"])
    fig.add_trace(
        go.Scatter(
            x=band["step"],
            y=band["upper"],
            mode="lines",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=band["step"],
            y=band["lower"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(168,107,18,0.18)",
            name="Estimated range",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trend["step"],
            y=trend["observed"],
            mode="lines+markers",
            line={"color": ui.OBSERVED, "width": 2},
            name="● Observed",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=trend["step"],
            y=trend["inferred"],
            mode="lines+markers",
            line={"color": ui.INFERRED, "width": 2, "dash": "dash"},
            marker={"symbol": "circle-open"},
            name="◐ Inferred",
        )
    )
fig.update_layout(
    height=320,
    margin={"l": 8, "r": 8, "t": 10, "b": 8},
    paper_bgcolor=ui.PANEL,
    plot_bgcolor=ui.PANEL,
    legend={"orientation": "h", "y": 1.1},
    xaxis={"title": "Second of replay"},
    yaxis={"title": ui.feature_label(feature)},
)
st.plotly_chart(fig, config={"displayModeBar": False})
st.caption(
    "Solid blue: measured by a healthy sensor. Dashed amber with a band: estimated. "
    "Gaps: no measurement and no estimate."
)

st.subheader("What the cross-sensor model relies on")
if key not in session.engine.estimators:
    # No healthy sensor is left, so only the sensor's own last reading is available.
    st.caption(
        "No other sensor is working, so this estimate comes only from the sensor's own last "
        "healthy reading. There is no cross-sensor model to describe."
    )
    st.caption(f"Sensor channels: {channels}.")
    st.stop()
model = session.engine.estimators[key]._model
imp = pd.Series(model.feature_importances_, index=session.engine.estimators[key].input_names)
top = imp.sort_values(ascending=False).head(8)
bars = go.Figure(
    go.Bar(
        x=top.values[::-1],
        y=[ui.feature_label(n) for n in top.index[::-1]],
        orientation="h",
        marker_color=ui.OBSERVED,
    )
)
bars.update_layout(
    height=300,
    margin={"l": 8, "r": 8, "t": 10, "b": 8},
    paper_bgcolor=ui.PANEL,
    plot_bgcolor=ui.PANEL,
    xaxis={"title": "Importance across training data"},
)
st.plotly_chart(bars, config={"displayModeBar": False})
from_model = sum(1 for v in est.feature_estimator.values() if v != "history")
st.caption(
    "Which inputs the model that predicts this sensor from the other sensors uses most, across all "
    "training data. It applies only to readings marked “other sensors” in the table above "
    f"({from_model} of {len(est.values)} right now); readings marked “its last reading” come "
    "from the sensor's own last healthy second instead. This is not proof of cause for this "
    "particular second."
)
st.caption(f"Sensor channels: {channels}.")
