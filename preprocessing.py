import os
import re
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder

DROP_COLUMNS = ["Unnamed: 0", "ID", "Customer_ID", "Name", "SSN"]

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
    value = str(value)
    match = re.search(r"(\d+)\s+Years?\s+and\s+(\d+)\s+Months?", value)
    if match:
        year = int(match.group(1))
        month = int(match.group(2))
        return year * 12 + month
    return None


if __name__ == "__main__":
    # --- DYNAMIC PATH LOGIC ---
    if os.environ.get("SM_CHANNEL_INPUT") or os.path.exists("/opt/ml/processing"):
        input_dir = "/opt/ml/processing/ingested"
        out_train = "/opt/ml/processing/train"
        out_test = "/opt/ml/processing/test"
        out_model = "/opt/ml/processing/model"
    else:
        input_dir = "/home/ec2-user/SageMaker/data_C_deployment/ingested"
        out_train = "/home/ec2-user/SageMaker/data_C_deployment/train"
        out_test = "/home/ec2-user/SageMaker/data_C_deployment/test"
        out_model = "/home/ec2-user/SageMaker/data_C_deployment/model"

    os.makedirs(out_train, exist_ok=True)
    os.makedirs(out_test, exist_ok=True)
    os.makedirs(out_model, exist_ok=True)

    input_file = os.path.join(input_dir, "data_C.csv")

    if os.path.exists(input_file):
        df = pd.read_csv(input_file)

        X = df.drop(columns=DROP_COLUMNS + ["Credit_Score"])
        y = df["Credit_Score"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Clean numeric columns that were loaded as text (e.g. "28_", "809.98_")
        for col in NUMERIC_STRING:
            X_train[col] = X_train[col].astype(str).str.replace("_", "")
            X_test[col] = X_test[col].astype(str).str.replace("_", "")

            X_train[col] = pd.to_numeric(X_train[col], errors="coerce")
            X_test[col] = pd.to_numeric(X_test[col], errors="coerce")

        # "22 Years and 1 Months" -> 265 (months)
        X_train["Credit_History_Age"] = X_train["Credit_History_Age"].apply(convert_history)
        X_test["Credit_History_Age"] = X_test["Credit_History_Age"].apply(convert_history)

        # Encode categorical features (fit on train only, to avoid leakage)
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_train[CATEGORICAL] = encoder.fit_transform(X_train[CATEGORICAL])
        X_test[CATEGORICAL] = encoder.transform(X_test[CATEGORICAL])

        # Encode target
        label_encoder = LabelEncoder()
        y_train = label_encoder.fit_transform(y_train)
        y_test = label_encoder.transform(y_test)

        # Persist the fitted encoders. inference.py needs the *exact* same ones,
        # so we save them next to where train.py will save the model - all three
        # end up bundled together into model.tar.gz in deploy_endpoint.ipynb.
        joblib.dump(encoder, os.path.join(out_model, "encoder.joblib"))
        joblib.dump(label_encoder, os.path.join(out_model, "label_encoder.joblib"))

        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True)

        train_df = X_train.copy()
        train_df["Credit_Score"] = y_train

        test_df = X_test.copy()
        test_df["Credit_Score"] = y_test

        train_df.to_csv(os.path.join(out_train, "train.csv"), index=False)
        test_df.to_csv(os.path.join(out_test, "test.csv"), index=False)
        print("✅ Preprocessing complete.")
    else:
        print(f"❌ Error: {input_file} not found!")
