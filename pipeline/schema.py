import pandas as pd

RAW_REQUIRED_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

RAW_ALLOWED_HOME_OWNERSHIP = {"RENT", "OWN", "MORTGAGE", "OTHER"}
RAW_ALLOWED_LOAN_INTENT = {
    "DEBTCONSOLIDATION",
    "EDUCATION",
    "HOMEIMPROVEMENT",
    "MEDICAL",
    "PERSONAL",
    "VENTURE",
}
RAW_ALLOWED_DEFAULT_ON_FILE = {"Y", "N"}
RAW_ALLOWED_LOAN_GRADE = {"A", "B", "C", "D", "E", "F", "G"}


def validate_raw_schema(df_raw: pd.DataFrame) -> None:
    if not isinstance(df_raw, pd.DataFrame):
        raise TypeError("validate_raw_schema expects a pandas DataFrame")

    missing = [c for c in RAW_REQUIRED_COLUMNS if c not in df_raw.columns]
    if missing:
        raise ValueError(
            "Batch/Single scoring expects RAW input columns. Missing: "
            + ", ".join(missing)
        )

    def _norm_series(s: pd.Series) -> pd.Series:
        return s.astype(str).str.strip().str.upper()

    home = set(_norm_series(df_raw["person_home_ownership"]).unique())
    bad_home = sorted(list(home - RAW_ALLOWED_HOME_OWNERSHIP))
    if bad_home:
        raise ValueError(
            f"Invalid person_home_ownership values: {bad_home}. "
            f"Allowed: {sorted(list(RAW_ALLOWED_HOME_OWNERSHIP))}"
        )

    intent = set(_norm_series(df_raw["loan_intent"]).unique())
    bad_intent = sorted(list(intent - RAW_ALLOWED_LOAN_INTENT))
    if bad_intent:
        raise ValueError(
            f"Invalid loan_intent values: {bad_intent}. "
            f"Allowed: {sorted(list(RAW_ALLOWED_LOAN_INTENT))}"
        )

    default_flag = set(_norm_series(df_raw["cb_person_default_on_file"]).unique())
    bad_default = sorted(list(default_flag - RAW_ALLOWED_DEFAULT_ON_FILE))
    if bad_default:
        raise ValueError(
            f"Invalid cb_person_default_on_file values: {bad_default}. "
            f"Allowed: {sorted(list(RAW_ALLOWED_DEFAULT_ON_FILE))}"
        )

    grade = set(_norm_series(df_raw["loan_grade"]).unique())
    bad_grade = sorted(list(grade - RAW_ALLOWED_LOAN_GRADE))
    if bad_grade:
        raise ValueError(
            f"Invalid loan_grade values: {bad_grade}. "
            f"Allowed: {sorted(list(RAW_ALLOWED_LOAN_GRADE))}"
        )


def validate_feature_schema(df_features: pd.DataFrame, expected_features: list[str]) -> None:
    if not isinstance(df_features, pd.DataFrame):
        raise TypeError("validate_feature_schema expects a pandas DataFrame")

    missing = [c for c in expected_features if c not in df_features.columns]
    extra = [c for c in df_features.columns if c not in expected_features]

    if missing:
        raise ValueError(f"Missing required features: {set(missing)}")
    if extra:
        raise ValueError(f"Unexpected features produced: {set(extra)}")
