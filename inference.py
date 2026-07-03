"""SageMaker inference entry point.

Loads the trained RandomForest model together with the OrdinalEncoder and
LabelEncoder fitted in preprocessing.py, then applies the exact same
cleaning/encoding steps to raw request data before predicting.

Four functions form the SageMaker contract:
    model_fn   - load model + encoders from disk (called once per container)
    input_fn   - parse request body (called per request)
    predict_fn - preprocess + run inference (called per request)
    output_fn  - serialize response (called per request)
"""

import json
import os
import re

import joblib
import numpy as np
import pandas as pd


JSON_CONTENT_TYPE = "application/json"
CSV_CONTENT_TYPE = "text/csv"

FEATURE_NAMES = [
    "Month",
    "Age",
    "Occupation",
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Num_Bank_Accounts",
    "Num_Credit_Card",
    "Interest_Rate",
    "Num_of_Loan",
    "Type_of_Loan",
    "Delay_from_due_date",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Num_Credit_Inquiries",
    "Credit_Mix",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Credit_History_Age",
    "Payment_of_Min_Amount",
    "Total_EMI_per_month",
    "Amount_invested_monthly",
    "Payment_Behaviour",
    "Monthly_Balance",
]

CATEGORICAL = [
    "Month",
    "Occupation",
    "Type_of_Loan",
    "Credit_Mix",
    "Payment_of_Min_Amount",
    "Payment_Behaviour",
]

NUMERIC_STRING = [
    "Age",
    "Annual_Income",
    "Num_of_Loan",
    "Num_of_Delayed_Payment",
    "Changed_Credit_Limit",
    "Outstanding_Debt",
    "Credit_History_Age",
    "Amount_invested_monthly",
]


def convert_history(value):
    """'22 Years and 1 Months' -> 265 (total months)."""
    value = str(value)
    match = re.search(r"(\d+)\s+Years?\s+and\s+(\d+)\s+Months?", value)
    if match:
        year = int(match.group(1))
        month = int(match.group(2))
        return year * 12 + month
    return None


def model_fn(model_dir: str):
    """Load the trained model plus the fitted encoders it depends on."""
    model = joblib.load(os.path.join(model_dir, "model_C.joblib"))
    encoder = joblib.load(os.path.join(model_dir, "encoder.joblib"))
    label_encoder = joblib.load(os.path.join(model_dir, "label_encoder.joblib"))
    return {"model": model, "encoder": encoder, "label_encoder": label_encoder}


def input_fn(request_body, request_content_type: str) -> pd.DataFrame:
    """Parse incoming request body into a raw-feature DataFrame.

    Accepts JSON: {"instances": [[...23 raw values, same order as FEATURE_NAMES...]]}
    Or CSV: one row per instance, 23 comma-separated values (same order).
    Values should be raw/unprocessed, exactly like the columns in data_C.csv
    (e.g. Credit_History_Age as "22 Years and 1 Months", not a number).
    """
    if request_content_type == JSON_CONTENT_TYPE:
        payload = json.loads(request_body)
        instances = payload["instances"]
        return pd.DataFrame(instances, columns=FEATURE_NAMES)

    if request_content_type == CSV_CONTENT_TYPE:
        if isinstance(request_body, (bytes, bytearray)):
            request_body = request_body.decode("utf-8")
        rows = [
            line.split(",")
            for line in request_body.strip().splitlines()
            if line.strip()
        ]
        return pd.DataFrame(rows, columns=FEATURE_NAMES)

    raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data: pd.DataFrame, artifacts: dict) -> dict:
    """Apply the same preprocessing as preprocessing.py, then run inference."""
    model = artifacts["model"]
    encoder = artifacts["encoder"]
    label_encoder = artifacts["label_encoder"]

    df = input_data.copy()

    # Clean numeric columns that arrive as text (e.g. "28_", "809.98_")
    for col in NUMERIC_STRING:
        df[col] = df[col].astype(str).str.replace("_", "")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Credit_History_Age"] = df["Credit_History_Age"].apply(convert_history)

    # Encode categorical features with the encoder fitted during training
    df[CATEGORICAL] = encoder.transform(df[CATEGORICAL])
    df = df[model.feature_names_in_]

    probs = model.predict_proba(df)
    class_ids = np.argmax(probs, axis=1)
    labels = label_encoder.inverse_transform(class_ids)

    return {
        "probabilities": probs.tolist(),
        "predictions": class_ids.tolist(),
        "labels": labels.tolist(),
    }


def output_fn(prediction: dict, accept_content_type: str):
    """Serialize the prediction dict for the response body."""
    if accept_content_type == JSON_CONTENT_TYPE:
        return json.dumps(prediction), JSON_CONTENT_TYPE
    raise ValueError(f"Unsupported accept type: {accept_content_type}")
