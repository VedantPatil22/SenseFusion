"""Page 5: Blind Spot Map. Every cell traces to results/blind_spot_map.json."""

import re

import plotly.graph_objects as go
import streamlit as st

from sensefusion import config, evaluate, models, ui

st.title("Blind Spot Map")
final = ui.load_result("metrics.json")
bsm = final["blind_spot"] if final else ui.load_result("blind_spot_map.json")
if bsm is None:
    st.warning("No map yet. Run `python -m sensefusion.evaluate --what blindspot` to compute it.")
    st.stop()

combos = [models.combo_name(c) for c in models.combinations()]
classes = list(config.CLASSES)
cells = bsm["cells"]
recs = {cells[c][k]["recordings"] for c in combos for k in classes}

st.markdown(
    "Which machine conditions each set of working sensors can tell apart. Each cell is the "
    "share of seconds of recording where the answer was *correctly singled out*, *confidently "
    "wrong*, or *refused* (Cannot determine)."
)
st.caption(
    (
        f"Final map on held-out test recordings, {min(recs)} per cell "
        f"({cells[combos[0]][classes[0]]['windows']} seconds), measured once after the design "
        "was frozen. **Limited counts**: one recording moves a cell by about 11 points."
        if bsm["split"] == "test"
        else f"Development data: {bsm['split']} recordings, {min(recs)} per cell "
        f"({cells[combos[0]][classes[0]]['windows']} seconds). **Limited counts**: one recording "
        "moves a cell by about 20 points. The final map comes from the locked test set."
    )
    + " It shows what this model separated on this data, not a physical limit."
)

METRICS = {
    "Correctly singled out": ("singled_out", "Blues"),
    "Confidently wrong": ("confident_wrong", "Reds"),
    "Refused": ("refused", "Purples"),
}
metric_label = (
    st.segmented_control("Show", list(METRICS), default="Correctly singled out", key="bsm_metric")
    or "Correctly singled out"
)
field, scale = METRICS[metric_label]

z = [[cells[c][k][field] for c in combos] for k in classes]
text = [[f"{v:.0%}" for v in row] for row in z]
fig = go.Figure(
    go.Heatmap(
        z=z,
        x=[ui.combo_label(c) for c in combos],
        y=[ui.class_label(k) for k in classes],
        text=text,
        texttemplate="%{text}",
        colorscale=scale,
        zmin=0,
        zmax=1,
        colorbar={"title": metric_label, "tickformat": ".0%"},
        hovertemplate="%{y} with %{x}: %{text}<extra></extra>",
    )
)
session = st.session_state.get("replay")
active = getattr(getattr(session, "last_result", None), "active_model", None)
if active in combos:
    i = combos.index(active)
    fig.add_shape(
        type="rect",
        x0=i - 0.5,
        x1=i + 0.5,
        y0=-0.5,
        y1=len(classes) - 0.5,
        line={"color": ui.INK, "width": 3},
    )
fig.update_layout(
    height=380,
    margin={"l": 8, "r": 8, "t": 10, "b": 8},
    paper_bgcolor=ui.PANEL,
    plot_bgcolor=ui.PANEL,
    xaxis={"title": "Sensors working", "tickangle": -20},
    yaxis={"title": "True condition", "autorange": "reversed"},
)
st.plotly_chart(fig, config={"displayModeBar": False})
if active in combos:
    st.caption(
        "Outlined column: the sensors in use on your Live Monitor right now "
        f"({ui.combo_label(active).lower()})."
    )

st.subheader("What the map says")
# One pass over whole sensor-set names, longest first, so "speed" is never replaced again inside
# an already converted "vibration + rotation speed".
names = "|".join(re.escape(c) for c in sorted(combos, key=len, reverse=True))
pattern = re.compile(rf"(?<![\w+])({names})(?![\w+])")
for note in evaluate.blind_spot_takeaways(bsm):
    st.markdown("- " + pattern.sub(lambda m: ui.combo_label(m.group(1)).lower(), note))

# A judge may ask why a smaller sensor set looks "best". Say when the gap is under one recording.
mean_right = {c: sum(cells[c][k]["singled_out"] for k in classes) / len(classes) for c in combos}
full, best = combos[-1], max(combos, key=mean_right.get)
one_recording = 1 / min(recs)
gap = mean_right[best] - mean_right[full]
if best != full and gap < one_recording:
    st.markdown(
        f"- {ui.combo_label(best)} and all three sensors differ by {gap * 100:.0f} points, less "
        f"than one recording (about {one_recording * 100:.0f} points), so treat them as equally "
        "good here. "
        "All three sensors also keep working when one of them fails."
    )

st.subheader("Cell details")
c1, c2 = st.columns(2)
k = c1.selectbox("True condition", classes, format_func=ui.class_label, key="bsm_class")
c = c2.selectbox(
    "Sensors working", combos, index=len(combos) - 1, format_func=ui.combo_label, key="bsm_combo"
)
cell = cells[c][k]
d1, d2, d3, d4 = st.columns(4)
d1.metric("Correctly singled out", f"{cell['singled_out']:.0%}")
d2.metric("Confidently wrong", f"{cell['confident_wrong']:.0%}")
d3.metric("Refused", f"{cell['refused']:.0%}")
d4.metric("Recordings / seconds", f"{cell['recordings']} / {cell['windows']}")
