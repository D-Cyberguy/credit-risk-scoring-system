import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Credit Risk Scoring System", layout="wide")

st.title("🏦 Credit Risk Scoring System")

st.write(
    """
This application provides batch and single applicant scoring using a trained model.

Inputs are RAW applicant fields.
The system validates, cleans, engineers features internally, then scores.
"""
)
