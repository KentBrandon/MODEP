"""
Streamlit UI for the Credit Score classifier hosted on SageMaker.

Reads endpoint name and region from environment variables.
boto3 picks up AWS credentials from:
  - the EC2 instance profile (when running on EC2 with LabInstanceProfile), OR
  - ~/.aws/credentials (when running locally)
"""

import json
import os

import boto3
import streamlit as st
from botocore.exceptions import ClientError, NoCredentialsError


ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "credit-score-endpoint")
REGION = os.environ.get("AWS_REGION", "us-east-1")


@st.cache_resource
def get_runtime_client():
    return boto3.client("sagemaker-runtime", region_name=REGION)


def invoke_endpoint(features: list) -> dict:
    runtime = get_runtime_client()
    payload = {"instances": [features]}
    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload),
    )
    return json.loads(response["Body"].read().decode("utf-8"))


st.title("Credit Score Prediction")
st.write("Masukkan data pelanggan untuk memprediksi Credit Score via SageMaker.")

# 1. Setup User Inputs (raw values -- preprocessing happens inside inference.py)
month = st.selectbox(
    "Month",
    ["January", "February", "March", "April", "May", "June",
     "July", "August", "September", "October", "November", "December"]
)
age = st.number_input("Age", min_value=18, value=30, step=1)
occupation = st.text_input("Occupation", "Engineer")
annual_income = st.number_input("Annual Income", value=50000.0)
monthly_salary = st.number_input("Monthly Inhand Salary", value=4000.0)
num_bank_accounts = st.number_input("Number of Bank Accounts", min_value=0, value=2, step=1)
num_credit_card = st.number_input("Number of Credit Cards", min_value=0, value=3, step=1)
interest_rate = st.number_input("Interest Rate", min_value=0, value=10, step=1)
num_loan = st.number_input("Number of Loan", min_value=0, value=1, step=1)
type_of_loan = st.text_input("Type of Loan", "Auto Loan")
delay = st.number_input("Delay from Due Date", value=5, step=1)
delayed_payment = st.number_input("Number of Delayed Payment", value=3.0)
changed_credit_limit = st.number_input("Changed Credit Limit", value=5.0)
credit_inquiries = st.number_input("Number of Credit Inquiries", value=2.0)
credit_mix = st.selectbox("Credit Mix", ["Good", "Standard", "Bad"])
outstanding_debt = st.number_input("Outstanding Debt", value=500.0)
credit_utilization = st.number_input("Credit Utilization Ratio", value=30.0)
credit_history = st.text_input("Credit History Age", "22 Years and 1 Months")
payment_min = st.selectbox("Payment of Minimum Amount", ["Yes", "No", "NM"])
emi = st.number_input("Total EMI per Month", value=50.0)
invest = st.number_input("Amount Invested Monthly", value=100.0)
payment_behaviour = st.text_input("Payment Behaviour", "Low_spent_Small_value_payments")
monthly_balance = st.number_input("Monthly Balance", value=300.0)

if st.button("Predict", type="primary"):
    features = [
        month, age, occupation, annual_income, monthly_salary,
        num_bank_accounts, num_credit_card, interest_rate, num_loan,
        type_of_loan, delay, delayed_payment, changed_credit_limit,
        credit_inquiries, credit_mix, outstanding_debt, credit_utilization,
        credit_history, payment_min, emi, invest, payment_behaviour,
        monthly_balance,
    ]
    try:
        result = invoke_endpoint(features)
    except NoCredentialsError:
        st.error(
            "No AWS credentials found. If running on EC2, attach LabInstanceProfile. "
            "If running locally, configure ~/.aws/credentials."
        )
    except ClientError as e:
        st.error(f"AWS error: {e.response['Error'].get('Message', str(e))}")
    else:
        label = result["labels"][0]
        probs = result["probabilities"][0]

        st.success(f"Predicted Credit Score: **{label}**")
        st.write("Class probabilities:")
        st.bar_chart({"probability": probs})
