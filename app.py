"""SenseFusion Streamlit entry point. Pages are added in Phase 5."""

import streamlit as st

st.set_page_config(page_title="SenseFusion", layout="wide")


def home() -> None:
    st.title("SenseFusion")
    st.caption("Know what you don't know: missing-sensor intelligence for rotating machinery.")
    st.info(
        "Prototype under construction. The demo replays recorded lab data (MaFaulDa) "
        "with sensor failures injected on purpose."
    )


st.navigation([st.Page(home, title="Home", default=True)]).run()
