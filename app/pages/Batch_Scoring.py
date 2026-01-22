import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.inference import run_inference, get_expected_raw_columns


st.set_page_config(page_title="Batch Credit Risk Scoring", layout="wide")

st.title("📊 Batch Credit Risk Scoring")

st.write(
    """
Upload a CSV containing RAW applicant data.
The app will validate, clean, engineer features, and score.
"""
)

expected_cols = get_expected_raw_columns()
st.caption("Expected RAW columns:")
st.code(", ".join(expected_cols))

template_df = pd.DataFrame(columns=expected_cols)
st.download_button(
    "Download CSV template",
    data=template_df.to_csv(index=False).encode("utf-8"),
    file_name="credit_risk_raw_template.csv",
    mime="text/csv",
)

uploaded_file = st.file_uploader("Upload RAW CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df_raw = pd.read_csv(uploaded_file)

        st.subheader("Uploaded data preview")
        st.dataframe(df_raw.head())

        with st.spinner("Scoring applications..."):
            results = run_inference(df_raw)

        output_df = pd.concat([df_raw.reset_index(drop=True), results], axis=1)

        st.subheader("Scoring results")
        st.dataframe(output_df)

        st.download_button(
            "Download scored results",
            data=output_df.to_csv(index=False).encode("utf-8"),
            file_name="credit_risk_scored_output.csv",
            mime="text/csv",
        )

    except Exception as e:
        st.error("❌ File processing failed.")
        st.error(str(e))
        st.info("Make sure you are uploading RAW data, not feature-engineered columns.")
