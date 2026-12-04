"""Help & Guide: everything a first-time visitor might need, in one place."""

import streamlit as st

st.title("Help & Guide")
st.markdown(
    "SenseFusion replays lab recordings of a rotating machine, one second at a time, from three "
    "sensors: vibration, sound and rotation speed. You break the sensors; it has to notice, keep "
    "judging the machine with what still works, and say when it cannot tell."
)

st.subheader("A two-minute tour")
st.markdown(
    "1. Open **Live Monitor** and press **Step** twice. All three sensors show ✓ OK, and the "
    "coloured tag gives the machine's condition with *strong* evidence.\n"
    "2. In the **Simulator**, set the **Vibration sensor** to **Disconnect** and press **Step** "
    "three times. Vibration turns ✕ Missing, and its panel says why (*no data received*). The tag "
    "usually changes to *Cannot determine*, and the lost readings appear as estimates in amber.\n"
    "3. Open **Inside the Estimate** to see the estimates with their likely range, and the trend "
    "line turning from solid blue (measured) to dashed amber (estimated). The verdict ignores "
    "these estimates: only sensors marked ✓ OK count as evidence.\n"
    "4. With vibration still off, open **Blind Spot Map**. The outlined column shows which "
    "conditions sound and speed alone can still tell apart; set **Show** to *Refused* to see how "
    "often it declines to guess.\n"
    "5. Back on Live Monitor, set Vibration to **Healthy** and press **Step** three times. It "
    "shows Recovering 1/3, 2/3, then ✓ OK. **Recovery & Trust** shows the comparisons behind it.\n"
    "6. Press **Mystery failure**, then **Step**. One sensor breaks and nobody is told which. "
    "Open the **Evaluation view** at the bottom of Live Monitor to check whether SenseFusion "
    "found it.\n"
    "7. Finish on **Proof & Limits** for the measured results and what the system cannot do."
)
st.page_link(
    "views/live_monitor.py", label="Start on Live Monitor", icon=":material/monitor_heart:"
)

st.subheader("What each failure does")
st.markdown(
    "| You choose in the Simulator | The sensor shows | Reason given |\n"
    "|---|---|---|\n"
    "| Disconnect | ✕ Missing | no data received |\n"
    "| Stuck | ⚠ Degraded | flat signal (stuck) |\n"
    "| Packet loss, up to half the samples | ⚠ Degraded | samples lost |\n"
    "| Packet loss, more than half | ✕ Missing | samples lost |\n"
    "| Noise on vibration or rotation speed | ⚠ Degraded | noise level too high, or readings "
    "unlike normal operation |\n"
    "| Noise on sound, level 1.0 or more | ⚠ Degraded | inconsistent with other sensors |\n"
    "| Noise on sound, level about 0.3 | usually ✓ OK | missed: a known limit, measured on "
    "Proof & Limits |\n"
    "| Mystery failure: an old second replayed | ⚠ Degraded | repeated data (an old second "
    "replayed) |\n"
    "| Back to Healthy | ↻ Recovering 1/3 to 3/3, then ✓ OK | |\n\n"
    "The microphone's own signal already looks like noise, so noise on it is caught by comparing "
    "it with what vibration and speed predict for it. No other sensor predicts vibration well "
    "enough to cross-check it, so vibration relies on its own checks."
)

st.subheader("Which page answers what")
for path, label, icon, question in (
    (
        "views/live_monitor.py",
        "Live Monitor",
        ":material/monitor_heart:",
        "Which sensors can I trust right now, and what state is the machine in?",
    ),
    (
        "views/estimate.py",
        "Inside the Estimate",
        ":material/query_stats:",
        "What would the broken sensor read, and how sure is that estimate?",
    ),
    (
        "views/recovery.py",
        "Recovery & Trust",
        ":material/restart_alt:",
        "When is a returning sensor trusted again, and did the estimates hold up?",
    ),
    (
        "views/blind_spot.py",
        "Blind Spot Map",
        ":material/grid_view:",
        "If only some sensors work, which faults can still be told apart?",
    ),
    (
        "views/proof.py",
        "Proof & Limits",
        ":material/fact_check:",
        "How well does it work on recordings it never saw, and where does it fall short?",
    ),
):
    c1, c2 = st.columns([1.4, 3], vertical_alignment="center")
    c1.page_link(path, label=label, icon=icon)
    c2.markdown(question)

st.subheader("Run it on your own computer")
st.markdown(
    "You need Python 3.12 and git. In PowerShell on Windows:\n"
    "```powershell\n"
    "git clone https://github.com/VedantPatil22/SenseFusion.git\n"
    "cd SenseFusion\n"
    "py -3.12 -m venv .venv\n"
    ".venv\\Scripts\\python -m pip install --require-hashes -r requirements-lock.txt\n"
    ".venv\\Scripts\\python -m sensefusion.prepare --run\n"
    "```\n"
    "The first run downloads the 196 recordings it uses (about 1.3 GB) from the official MaFaulDa "
    "server, trains the models and opens the site at http://localhost:8501. It took about 15 "
    "minutes on our laptop. On macOS or Linux, and for more detail, see the "
    "[README on GitHub](https://github.com/VedantPatil22/SenseFusion#run-it-in-one-command)."
)

st.subheader("Words used on the site")
g1, g2 = st.columns(2, gap="large")
g1.markdown(
    "**Machine conditions**\n\n"
    "- **Normal:** nothing wrong.\n"
    "- **Imbalance:** the rotor's mass is uneven, so it shakes once per turn.\n"
    "- **Horizontal / vertical misalignment:** the two shafts are offset sideways or up and "
    "down, which strains the coupling.\n"
    "- **Cannot determine:** the evidence fits more than one condition, so it does not guess.\n\n"
    "**Sensor status**\n\n"
    "- ✓ **OK:** passed every check; used as evidence.\n"
    "- ⚠ **Degraded:** sending data, but something is wrong with it.\n"
    "- ✕ **Missing:** no data, or more than half of it lost.\n"
    "- ↻ **Recovering 1/3:** back, and being checked before it is trusted again."
)
g2.markdown(
    "**Labels and numbers**\n\n"
    "- ● **Observed:** measured by a working sensor; used as evidence.\n"
    "- ◐ **Inferred:** estimated from the other sensors or the sensor's last healthy reading; "
    "shown for information and kept out of the verdict.\n"
    "- ○ **Unknown:** nothing usable.\n"
    "- **Likely low / likely high:** the range the true reading falls in about 9 times out of 10.\n"
    "- **Quality score:** how normal a sensor's readings look (1 = typical, 0 = far from normal). "
    "Not a probability.\n"
    "- **Model score:** how strongly the model leans to each condition, from working sensors "
    "only.\n"
    "- **Second / window:** the data plays one second at a time; each recording is about five "
    "seconds long and loops."
)
