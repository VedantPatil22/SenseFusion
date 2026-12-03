"""SenseFusion Streamlit entry point: `python -m streamlit run app.py`."""

import streamlit as st

from sensefusion import ui

st.set_page_config(page_title="SenseFusion", page_icon="⚙", layout="wide")
ui.apply_style()

pages = [
    st.Page("views/home.py", title="Home", icon="🏠", default=True),
    st.Page("views/live_monitor.py", title="Live Monitor", icon="📟"),
    st.Page("views/estimate.py", title="Inside the Estimate", icon="🔍"),
    st.Page("views/recovery.py", title="Recovery & Trust", icon="🔁"),
    st.Page("views/blind_spot.py", title="Blind Spot Map", icon="🗺"),
    st.Page("views/proof.py", title="Proof & Limits", icon="📊"),
]
nav = st.navigation(pages)
ui.sidebar_notices()
nav.run()
