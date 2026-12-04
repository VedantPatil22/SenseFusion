"""Page 1: Home. A judge should understand the project in 30 seconds."""

import streamlit as st
import streamlit.components.v1 as components

from sensefusion import pipeline_animation

st.title("SenseFusion")
st.markdown(
    "#### When a sensor on a machine fails, SenseFusion keeps assessing the machine with the "
    "sensors that still work, and says plainly what it measured, what it estimated and what "
    "it cannot know."
)

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("The problem")
    st.markdown(
        "Monitoring systems lose sensors all the time: cables come loose, microphones pick up "
        "noise, data packets drop. A typical system then either stops with *sensor unavailable* "
        "or quietly fills the gap with zeros or averages and carries on as if nothing happened. "
        "Either way, the person who has to act on the alert cannot tell how far to trust it."
    )
    st.subheader("Who it is for")
    st.markdown(
        "A **maintenance technician** responsible for a rotating machine such as a motor, fan or "
        "pump, whose question is: *can I trust this alert right now, and what should I do next?*"
    )
    st.subheader("What it does")
    st.markdown(
        "- **Checks every sensor** each second and marks it OK, Degraded or Missing, with the "
        "reason.\n"
        "- **Keeps working** with a model built for exactly the sensors that are still healthy.\n"
        "- **Estimates the missing sensor's key readings** with a range, always labelled "
        "*Inferred* and never used as evidence.\n"
        "- **Says *Cannot determine*** when the evidence does not single out one condition, and "
        "names the sensor to restore first.\n"
        "- **Checks itself after a repair**: compares its earlier estimates with the returned "
        "sensor before trusting it again.\n"
        "- **Shows its blind spots**: which faults each set of sensors can and cannot tell apart."
    )

with right:
    st.subheader("Try it in four steps")
    st.markdown(
        "1. Open **Live Monitor** and press **Play**. All three sensors are healthy.\n"
        "2. In the **Simulator** panel, break a sensor, or press **Mystery failure** to break "
        "one at random. SenseFusion is never told which.\n"
        "3. Watch it find the faulty sensor, change its assessment and estimate the missing "
        "readings (amber, dashed, with a range). The guide strip says where to look next.\n"
        "4. Restore the sensor and watch the recovery check before it is trusted again."
    )
    if st.button("Start the demo", type="primary"):
        st.switch_page("views/live_monitor.py")

st.subheader("How it works")
st.caption("A 12-second loop: all sensors healthy, the sound sensor fails, then it returns.")
components.html(pipeline_animation.HTML, height=390)
with st.expander("Same idea as a still diagram"):
    st.graphviz_chart(
        """
        digraph {
          rankdir=TB; node [shape=box, style="rounded", fontname="Helvetica", fontsize=11,
          color="#8B959C"]; edge [color="#8B959C"];
          rec [label="Recorded lab data\\n(vibration, sound, speed)"];
          inj [label="Failure you inject in the Simulator\\n(SenseFusion is not told)"];
          hc [label="Health and consistency checks\\nOK / Degraded / Missing"];
          clf [label="Model for the healthy sensors\\n(observed data only)", color="#1F5F8B"];
          dec [label="Assessment, evidence, next action\\nor Cannot determine"];
          est [label="Estimate of missing readings\\n(inferred, with range)", style="dashed",
               color="#A86B12"];
          rec -> inj -> hc -> clf -> dec; hc -> est; est -> dec [style=dotted,
          label=" shown, never used\\n as evidence", fontsize=9];
        }
        """
    )

st.subheader("Where to go")
pages = [
    (
        "views/live_monitor.py",
        "Live Monitor",
        "📟",
        "Start here. Play a recording, break a sensor, and watch the assessment change.",
    ),
    (
        "views/estimate.py",
        "Inside the Estimate",
        "🔍",
        "When a sensor is broken: what SenseFusion estimates in its place, and how sure it is.",
    ),
    (
        "views/recovery.py",
        "Recovery & Trust",
        "🔁",
        "When a sensor comes back: the check it must pass before it is trusted again.",
    ),
    (
        "views/blind_spot.py",
        "Blind Spot Map",
        "🗺",
        "Which faults each set of working sensors can and cannot tell apart.",
    ),
    (
        "views/proof.py",
        "Proof & Limits",
        "📊",
        "Measured results, comparisons with simpler methods, and what the system cannot do.",
    ),
]
for path, title, icon, purpose in pages:
    c1, c2 = st.columns([1.3, 4], vertical_alignment="center")
    c1.page_link(path, label=title, icon=icon)
    c2.markdown(purpose)

st.subheader("The machine conditions it recognises")
st.markdown(
    "The recordings come from a lab test rig: a motor turning a shaft and rotor. "
    "SenseFusion tells apart four conditions:\n\n"
    "- **Normal:** nothing wrong.\n"
    "- **Imbalance:** the rotor's mass is uneven, so the machine shakes once per turn.\n"
    "- **Horizontal misalignment:** the two shafts are offset sideways.\n"
    "- **Vertical misalignment:** the two shafts are offset up or down.\n\n"
    "When the evidence fits more than one of these, it answers **Cannot determine** instead of "
    "guessing. Healthy sensors and a healthy machine are different things: three working sensors "
    "can still report a faulty machine."
)

st.subheader("Potential value")
st.markdown(
    "Helps decide what to inspect and which sensor to repair first, without being misled by a "
    "broken sensor. This is potential, not proven: the measured results and their limits are on "
    "**Proof & Limits**."
)
st.caption(
    "Prototype for the SpectoV National Hackathon (SNH '26, problem SNH-AI-04). Built with Python, "
    "NumPy, SciPy, pandas, scikit-learn (random forests, split-conformal uncertainty) and "
    "Streamlit. Data: MaFaulDa lab recordings (UFRJ), replayed with failures injected on purpose. "
    "Not connected to any machine and not a safety system."
)
