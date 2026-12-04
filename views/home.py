"""Page 1: Home. A judge should understand the project in 30 seconds."""

import streamlit as st
import streamlit.components.v1 as components

from sensefusion import pipeline_animation

st.title("SenseFusion")
pitch, start = st.columns([4, 1.2], vertical_alignment="center", gap="large")
pitch.markdown(
    "#### When a sensor on a machine fails, SenseFusion keeps assessing the machine with the "
    "sensors that still work, and says plainly what it measured, what it estimated and what "
    "it cannot know."
)
if start.button("Start the demo", type="primary", width="stretch", key="start_top"):
    st.switch_page("views/live_monitor.py")
start.caption("About two minutes. No setup needed.")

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
        "Every second it checks each sensor and marks it OK, Degraded or Missing, with the "
        "reason. It then judges the machine using only the sensors it trusts, with a model "
        "trained for exactly that set of sensors.\n\n"
        "If a sensor is lost, it estimates that sensor's main readings and shows them with a "
        "range, marked as estimates. They are never fed into the diagnosis. When the evidence "
        "could point to more than one fault, it says *Cannot determine* and tells you which "
        "sensor would settle it. When a sensor comes back, it compares the new readings with its "
        "earlier estimates for a few seconds before trusting it again.\n\n"
        "The Blind Spot Map shows which faults each set of sensors can and cannot tell apart."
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
    if st.button("Start the demo", type="primary", key="start_steps"):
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
        ":material/monitor_heart:",
        "Start here. Play a recording, break a sensor, and watch the assessment change.",
    ),
    (
        "views/estimate.py",
        "Inside the Estimate",
        ":material/query_stats:",
        "When a sensor is broken: what SenseFusion estimates in its place, and how sure it is.",
    ),
    (
        "views/recovery.py",
        "Recovery & Trust",
        ":material/restart_alt:",
        "When a sensor comes back: the check it must pass before it is trusted again.",
    ),
    (
        "views/blind_spot.py",
        "Blind Spot Map",
        ":material/grid_view:",
        "Which faults each set of working sensors can and cannot tell apart.",
    ),
    (
        "views/proof.py",
        "Proof & Limits",
        ":material/fact_check:",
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
