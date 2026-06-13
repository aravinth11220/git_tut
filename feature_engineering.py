"""
feature_engineering.py
-----------------------
Reusable feature-engineering pipeline for the Customer Churn dataset.

The transformations are wrapped in a single function `engineer_features`
so they can be reused identically by:
  - the training script (src/train_model.py)
  - the Streamlit dashboard (app/streamlit_app.py)
  - any future batch-scoring job

Encoders/scalers are fit on the training data and persisted with joblib so
that the exact same transformation is applied at inference time.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Columns that are simple Yes/No (after special handling of "No xxx service")
BINARY_COLS = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

ADDON_COLS = [
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

CATEGORICAL_COLS = [
    "gender",
    "InternetService",
    "Contract",
    "PaymentMethod",
]


def _tenure_group(tenure: pd.Series) -> pd.Series:
    bins = [-1, 6, 12, 24, 48, 72]
    labels = ["0-6", "7-12", "13-24", "25-48", "49-72"]
    return pd.cut(tenure, bins=bins, labels=labels)


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning shared by both training and inference."""
    df = df.copy()

    # TotalCharges sometimes arrives as string with blanks (typical of the
    # real Telco dataset). Coerce to numeric and impute missing values.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["MonthlyCharges"] * df["tenure"].replace(0, 1)
    )

    # Drop duplicate customer ids if any
    if "customerID" in df.columns:
        df = df.drop_duplicates(subset="customerID")

    return df


def engineer_features(df: pd.DataFrame, encoders: dict | None = None, fit: bool = True):
    """
    Apply feature engineering to the raw churn dataframe.

    Parameters
    ----------
    df : raw dataframe (must contain the original Telco-style columns)
    encoders : dict of fitted LabelEncoders, required when fit=False
    fit : whether to fit new encoders (training) or reuse existing ones (inference)

    Returns
    -------
    X : engineered feature dataframe (numeric, model-ready)
    y : target series (0/1) if 'Churn' column exists, else None
    encoders : dict of fitted encoders (only meaningful if fit=True)
    """
    df = clean_raw_data(df)
    encoders = encoders or {}

    # ------------------------------------------------------------------
    # Target
    # ------------------------------------------------------------------
    y = None
    if "Churn" in df.columns:
        y = (df["Churn"] == "Yes").astype(int)

    # ------------------------------------------------------------------
    # New engineered features
    # ------------------------------------------------------------------
    df["TenureGroup"] = _tenure_group(df["tenure"])

    # Average monthly spend over the customer's lifetime
    df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    # Ratio of current monthly charge vs. historical average — a sudden
    # increase can be a churn driver (price-shock)
    df["ChargeIncreaseRatio"] = df["MonthlyCharges"] / df["AvgMonthlySpend"].replace(0, 1)

    # Count of subscribed "value-add" services (proxy for engagement/stickiness)
    service_cols = ADDON_COLS + ["InternetService", "PhoneService"]
    df["NumServices"] = 0
    for col in ADDON_COLS:
        df["NumServices"] += (df[col] == "Yes").astype(int)
    df["NumServices"] += (df["InternetService"] != "No").astype(int)
    df["NumServices"] += (df["PhoneService"] == "Yes").astype(int)

    # Flags
    df["HasInternet"] = (df["InternetService"] != "No").astype(int)
    df["IsNewCustomer"] = (df["tenure"] <= 6).astype(int)
    df["IsLongTermContract"] = (df["Contract"] != "Month-to-month").astype(int)
    df["HighMonthlyCharge"] = (df["MonthlyCharges"] > df["MonthlyCharges"].median()).astype(int)
    df["AutoPay"] = df["PaymentMethod"].str.contains("automatic").astype(int)

    # Total number of additional support/security services (retention levers)
    df["SupportServiceCount"] = (
        (df["OnlineSecurity"] == "Yes").astype(int)
        + (df["OnlineBackup"] == "Yes").astype(int)
        + (df["TechSupport"] == "Yes").astype(int)
        + (df["DeviceProtection"] == "Yes").astype(int)
    )

    # ------------------------------------------------------------------
    # Encode categorical / binary columns
    # ------------------------------------------------------------------
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)

    for col in BINARY_COLS:
        df[col] = (df[col] == "Yes").astype(int)

    # Service add-on columns: map Yes/No/"No xxx service" -> 1/0/0
    for col in ADDON_COLS:
        df[col] = (df[col] == "Yes").astype(int)

    # Label-encode multi-class categoricals (incl. new TenureGroup)
    label_encode_cols = CATEGORICAL_COLS + ["TenureGroup"]
    for col in label_encode_cols:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda v, le=le: le.transform([v])[0] if v in le.classes_ else -1
            )

    # ------------------------------------------------------------------
    # Final feature matrix
    # ------------------------------------------------------------------
    drop_cols = [c for c in ["customerID", "Churn"] if c in df.columns]
    X = df.drop(columns=drop_cols)

    # Ensure consistent column order for inference
    X = X.replace([np.inf, -np.inf], 0)

    return X, y, encoders
