"""SenseFusion Streamlit entry point: `python -m streamlit run app.py`."""

import streamlit as st

from sensefusion import setup_online, ui

st.set_page_config(page_title="SenseFusion", page_icon="⚙", layout="wide")
ui.apply_style()

if setup_online.needed():  # a fresh hosting server: fetch the data and train once, then open
    ui.sidebar_notices()
    setup_online.show()
    st.stop()

pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/live_monitor.py", title="Live Monitor", icon=":material/monitor_heart:"),
    st.Page("views/estimate.py", title="Inside the Estimate", icon=":material/query_stats:"),
    st.Page("views/recovery.py", title="Recovery & Trust", icon=":material/restart_alt:"),
    st.Page("views/blind_spot.py", title="Blind Spot Map", icon=":material/grid_view:"),
    st.Page("views/proof.py", title="Proof & Limits", icon=":material/fact_check:"),
    st.Page("views/guide.py", title="Help & Guide", icon=":material/help:"),
]
nav = st.navigation(pages)
ui.sidebar_notices()
nav.run()
