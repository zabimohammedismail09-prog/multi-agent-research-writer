"""Web version of the Research and Writer system. Run: streamlit run app.py"""
import os

import streamlit as st
from dotenv import load_dotenv

from graph import build_research_graph

load_dotenv()  # local runs read .env

# On Streamlit Cloud the keys come from the Secrets box
try:
    for key, value in st.secrets.items():
        os.environ[key] = str(value)
except FileNotFoundError:
    pass  # no secrets file on your own computer

st.title("Multi-Agent Research and Writer")

# Optional password, so strangers cannot use up your API quota
password = os.getenv("APP_PASSWORD")
if password and st.text_input("Password", type="password") != password:
    st.stop()

topic = st.text_input("Research topic", max_chars=200)

if st.button("Research") and topic.strip():
    try:
        with st.spinner("The agents are working..."):
            result = build_research_graph().invoke(
                {"topic": topic.strip(), "raw_results": "", "research_notes": "",
                 "final_report": "", "error": ""}
            )
        if result.get("error"):
            st.error(result["error"])
        else:
            st.markdown(result["final_report"])
    except Exception as exc:
        st.error(f"Something went wrong: {exc}")