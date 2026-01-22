import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.inference import run_inference


st.set_page_config(page_title="Single Applicant Scoring", layout="wide")

st.title("🧾 Single Applicant Scoring")
st.write("Enter applicant details and score the application.")

home_ownership_options = ["RENT", "OWN", "MORTGAGE", "OTHER"]
loan_intent_options = [
    "DEBTCONSOLIDATION",
    "EDUCATION",
    "HOMEIMPROVEMENT",
    "MEDICAL",
    "PERSONAL",
    "VENTURE",
]
loan_grade_options = ["A", "B", "C", "D", "E", "F", "G"]
default_on_file_options = ["N", "Y"]

with st.form("single_applicant_form"):
    col1, col2 = st.columns(2)

    with col1:
        person_age = st.number_input("Age", min_value=18, max_value=100, value=30)
        person_income = st.number_input("Annual Income", min_value=0, value=50000)
        person_emp_length = st.number_input("Employment Length (years)", min_value=0, max_value=60, value=5)
        cb_person_cred_hist_length = st.number_input("Credit History Length (years)", min_value=0, max_value=80, value=5)

    with col2:
        loan_amnt = st.number_input("Loan Amount", min_value=0, value=10000)
        loan_int_rate = st.number_input("Interest Rate", min_value=0.0, max_value=100.0, value=12.0)
        loan_percent_income = st.number_input("Loan Percent of Income", min_value=0.0, max_value=5.0, value=0.2)
        cb_person_default_on_file = st.selectbox("Has Previous Default?", default_on_file_options, index=0)

    person_home_ownership = st.selectbox("Home Ownership", home_ownership_options, index=0)
    loan_intent = st.selectbox("Loan Intent", loan_intent_options, index=0)
    loan_grade = st.selectbox("Loan Grade", loan_grade_options, index=1)

    submitted = st.form_submit_button("Score Application")

if submitted:
    try:
        raw_input = {
            "person_age": person_age,
            "person_income": person_income,
            "person_home_ownership": person_home_ownership,
            "person_emp_length": person_emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "cb_person_default_on_file": cb_person_default_on_file,
            "cb_person_cred_hist_length": cb_person_cred_hist_length,
        }

        with st.spinner("Scoring applicant..."):
            result = run_inference(raw_input)

        st.subheader("Result")
        st.dataframe(result)

    except Exception as e:
        st.error("❌ Scoring failed.")
        st.error(str(e))
