"""Page 1: Home. A judge should understand the project, and find where to check it, in a minute."""

import streamlit as st

from sensefusion import pipeline_animation

# --- hero ---------------------------------------------------------------------------------------
st.title("SenseFusion")
hero, cta = st.columns([4, 1.25], vertical_alignment="center", gap="large")
hero.markdown(
    "### When a sensor fails, it keeps judging the machine and says what it can't know.\n"
    "A monitoring aid for rotating machines. It works out which sensors to trust, estimates "
    "the readings it has lost, and refuses to guess when the evidence is too thin."
)
if cta.button("Start the demo", type="primary", width="stretch"):
    st.switch_page("views/live_monitor.py")
cta.caption("Takes about two minutes. Nothing to install.")

# --- the story in motion -------------------------------------------------------------------
st.subheader("See it in 12 seconds")
st.iframe(  # our own fixed HTML, never user input
    pipeline_animation.HTML,
    height=345,
    alt="Animation: the sound sensor fails, its readings are estimated, and it is checked "
    "for three seconds after it returns.",
)
with st.expander("Same idea as a still diagram"):
    st.graphviz_chart(
        """
        digraph {
          rankdir=LR; node [shape=box, style="rounded", fontname="Helvetica", fontsize=11,
          color="#8B959C"]; edge [color="#8B959C"];
          rec [label="Recorded lab data\\n(vibration, sound, speed)"];
          inj [label="Failure you inject\\n(SenseFusion is not told)"];
          hc [label="Health and\\nconsistency checks"];
          clf [label="Model for the\\ntrusted sensors", color="#1F5F8B"];
          dec [label="Assessment and\\nnext action"];
          est [label="Estimated readings\\n(inferred, with range)", style="dashed",
               color="#A86B12"];
          rec -> inj -> hc -> clf -> dec; hc -> est; est -> dec [style=dotted,
          label=" shown, never\\n used as evidence", fontsize=9];
        }
        """
    )

# --- try it -------------------------------------------------------------------------------------
st.subheader("Try it")
steps = st.columns(4, gap="medium")
steps[0].markdown("**1. Play**  \nOpen Live Monitor and press Play. All three sensors work.")
steps[1].markdown(
    "**2. Break a sensor**  \nUse the Simulator, or press Mystery failure to break one at "
    "random. SenseFusion is not told which."
)
steps[2].markdown(
    "**3. Watch it adapt**  \nIt finds the faulty sensor and changes its verdict. The lost "
    "readings appear as estimates in amber."
)
steps[3].markdown(
    "**4. Restore it**  \nThe sensor must agree with the others for three seconds before it "
    "is trusted again."
)

# --- problem, user, answer ------------------------------------------------------------------
st.divider()
p1, p2, p3 = st.columns(3, gap="large")
p1.markdown(
    "#### The problem\n"
    "Sensors on machines fail all the time: cables come loose, microphones pick up noise, "
    "packets drop. Most systems then stop, or fill the gap with zeros or averages without "
    "saying so, and the person reading the alert can't tell how far to trust it."
)
p2.markdown(
    "#### Who it is for\n"
    "A maintenance technician looking after a motor, fan or pump, who needs to know: can I "
    "trust this alert right now, and what should I do next?"
)
p3.markdown(
    "#### What it does\n"
    "Every second, each sensor goes through eight health checks, and sound and speed are "
    "also compared with what the other sensors predict for them. The verdict comes from one "
    "of seven models, the one trained for exactly the sensors that passed. A failed sensor's "
    "readings are estimated with a range but "
    "kept out of the verdict, and when two or more faults fit, the answer is *Cannot "
    "determine*."
)

# --- the brief, point by point ------------------------------------------------------------
st.divider()
st.subheader("What the challenge asks, and where to see it")
st.markdown(
    "Problem statement SNH-AI-04, *AI for Missing-Sensor Intelligence*. Each line names the "
    "page where you can check it yourself.\n\n"
    "| The brief asks the system to | Where to see it |\n"
    "|---|---|\n"
    "| **Detect missing or degraded** modalities | *Live Monitor*: each sensor panel shows "
    "✓ OK, ⚠ Degraded or ✕ Missing, with the reason it found |\n"
    "| **Estimate reliability** of the remaining modalities | *Live Monitor*: quality score "
    "and failed checks per sensor, plus a cross-check between sensors; *Recovery & Trust*: "
    "trust scores |\n"
    "| Generate a **temporary representation** of missing information | *Live Monitor* and "
    "*Inside the Estimate*: estimated readings with a likely range, removed once the sensor "
    "is trusted again |\n"
    "| **Quantify uncertainty** | Likely ranges, the candidate conditions, *Cannot determine*, "
    "the *Blind Spot Map*, and measured coverage on *Proof & Limits* |\n"
    "| Keep working without presenting **inference as observation** | The verdict uses only "
    "trusted sensors; estimates are marked ◐ Inferred, drawn dashed in amber, and never used as "
    "evidence |\n"
    "| **Recalibrate** when the sensor returns | *Live Monitor* and *Recovery & Trust*: "
    "Recovering 1/3 to 3/3, then trust and range updates |\n\n"
    "| Expected output | Where |\n"
    "|---|---|\n"
    "| At least **three modalities** | Vibration (six channels), sound and rotation speed |\n"
    "| Intentional **sensor failure** | The Simulator panel and Mystery failure on Live Monitor |\n"
    "| **Adaptive reconstruction** | A model for each set of working sensors; estimates switch "
    "between the other sensors and the sensor's own last reading as sensors come and go |\n"
    "| **Uncertainty visualisation** | Likely ranges, candidate conditions and the Blind Spot "
    "Map heatmap |"
)

# --- pages and conditions --------------------------------------------------------------------
st.divider()
g1, g2 = st.columns([1.1, 1], gap="large")
with g1:
    st.subheader("Pages")
    pages = [
        (
            "views/live_monitor.py",
            "Live Monitor",
            ":material/monitor_heart:",
            "Start here: play a recording and break sensors.",
        ),
        (
            "views/estimate.py",
            "Inside the Estimate",
            ":material/query_stats:",
            "What it estimates for a broken sensor, and how sure it is.",
        ),
        (
            "views/recovery.py",
            "Recovery & Trust",
            ":material/restart_alt:",
            "The check a sensor passes before it is trusted again.",
        ),
        (
            "views/blind_spot.py",
            "Blind Spot Map",
            ":material/grid_view:",
            "Which faults each set of sensors can tell apart.",
        ),
        (
            "views/proof.py",
            "Proof & Limits",
            ":material/fact_check:",
            "Measured results and what the system cannot do.",
        ),
    ]
    for path, title, icon, purpose in pages:
        c1, c2 = st.columns([1.4, 3], vertical_alignment="center")
        c1.page_link(path, label=title, icon=icon)
        c2.markdown(purpose)
with g2:
    st.subheader("Machine conditions")
    st.markdown(
        "The recordings come from a lab test rig: a motor turning a shaft and rotor.\n\n"
        "- **Normal:** nothing wrong.\n"
        "- **Imbalance:** the rotor's mass is uneven, so the machine shakes once per turn.\n"
        "- **Horizontal misalignment:** the two shafts are offset sideways.\n"
        "- **Vertical misalignment:** the two shafts are offset up or down.\n\n"
        "Three working sensors can still report a faulty machine: sensor health and machine "
        "condition are judged separately."
    )

st.divider()
st.caption(
    "Prototype for the SpectoV National Hackathon (SNH '26), AI track. Built with Python, "
    "scikit-learn (random forests and split-conformal uncertainty) and Streamlit. Data: MaFaulDa "
    "lab recordings from the Federal University of Rio de Janeiro, replayed with failures "
    "injected on purpose. Not connected to any machine and not a safety system. Measured "
    "results and limits are on Proof & Limits."
)
