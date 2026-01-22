import json
from pathlib import Path

import joblib
import pandas as pd

from pipeline.schema import validate_raw_schema, validate_feature_schema
from pipeline.cleaning import clean_raw_data
from pipeline.features import engineer_features


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "model"

MODEL_PATH = ARTIFACT_DIR / "gradient_boosting_model.joblib"
THRESHOLD_PATH = ARTIFACT_DIR / "decision_threshold.json"
FEATURE_SCHEMA_PATH = ARTIFACT_DIR / "feature_schema.json"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"


MODEL = joblib.load(MODEL_PATH)

with open(THRESHOLD_PATH, "r") as f:
    DECISION_THRESHOLD = float(json.load(f)["decision_threshold"])

with open(FEATURE_SCHEMA_PATH, "r") as f:
    FEATURE_SCHEMA = list(json.load(f)["feature_names"])

with open(METADATA_PATH, "r") as f:
    MODEL_METADATA = json.load(f)


def run_inference(data) -> pd.DataFrame:
    # Normalize input
    if isinstance(data, dict):
        df_raw = pd.DataFrame([data])
    elif isinstance(data, pd.DataFrame):
        df_raw = data.copy()
    else:
        raise TypeError("Input must be a dict or pandas DataFrame")

    # Remove pandas index artifacts if present
    df_raw = df_raw.loc[:, ~df_raw.columns.astype(str).str.contains(r"^Unnamed")]

    # Validate raw schema at entry
    validate_raw_schema(df_raw)

    # Clean
    df_clean = clean_raw_data(df_raw)

    # Feature engineering
    df_features = engineer_features(df_clean, FEATURE_SCHEMA)

    # Validate engineered feature schema
    validate_feature_schema(df_features, FEATURE_SCHEMA)

    # Predict probabilities
    probabilities = MODEL.predict_proba(df_features)[:, 1]

    # Apply threshold
    predictions = (probabilities >= DECISION_THRESHOLD).astype(int)

    # Output
    model_version = MODEL_METADATA.get("trained_on", MODEL_METADATA.get("version", "unknown"))

    output = pd.DataFrame(
        {
            "probability_default": probabilities,
            "prediction": predictions,
            "risk_label": ["High Risk" if p == 1 else "Low Risk" for p in predictions],
            "threshold_used": DECISION_THRESHOLD,
            "model_version": model_version,
        }
    )

    return output


def get_expected_raw_columns() -> list[str]:
    from pipeline.schema import RAW_REQUIRED_COLUMNS
    return list(RAW_REQUIRED_COLUMNS)
