"""Streamlit UI. Member 5 (or Member 1 in a 4-person team).

Reference: Week 10 Lab 2 / ui.py.
TODO: st.chat_input(), compiled workflow.invoke(), display summary, source URLs
and reflection status. Build/compile graph once rather than on each rerun.

Run using: python -m streamlit run main.py
"""

import streamlit as st

st.set_page_config(page_title="HIRA", page_icon="📚")
st.title("HIRA — Health Inquiry Research Assistant")
st.info("Starter repository only: the group must implement the agents and workflow.")
