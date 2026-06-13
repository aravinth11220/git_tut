"""
export_for_powerbi.py
----------------------
Prepares clean, flattened CSV files that can be loaded directly into
Power BI (or Tableau / Excel) for building the executive churn dashboard.

Outputs (in ../powerbi/data/):
  - churn_data.csv          : cleaned full dataset with engineered features
                               and human-readable categorical labels
  - scored_customers.csv     : every customer scored with the trained model
                               (churn_probability, risk_segment)
  - feature_importance.csv   : SHAP-based feature importance table
  - model_metrics.csv        : single-row table of model KPIs

Run from the `src/` folder:
    python export_for_powerbi.py
"""

import json
import os

import joblib
import pandas as pd

from feature_engineering import clean_raw_data, engineer_features

BASE_DIR = os.path.join("..")
DATA_PATH = os.path.join(BASE_DIR, "data", "customer_churn.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
OUT_DIR = os.path.join(BASE_DIR, "powerbi", "data")
os.makedirs(OUT_DIR, exist_ok=True)


def risk_segment(p):
    if p >= 0.7:
        return "High Risk"
    elif p >= 0.4:
        return "Medium Risk"
    return "Low Risk"


def main():
    raw = pd.read_csv(DATA_PATH)
    clean = clean_raw_data(raw)

    model = joblib.load(os.path.join(MODEL_DIR, "xgb_churn_model.joblib"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.joblib"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.joblib"))

    X, y, _ = engineer_features(raw, encoders=encoders, fit=False)
    X = X[feature_names]
    proba = model.predict_proba(X)[:, 1]

    # 1. Cleaned, human-readable dataset with key derived columns
    churn_data = clean.copy()
    churn_data["ChurnProbability"] = proba
    churn_data["RiskSegment"] = churn_data["ChurnProbability"].apply(risk_segment)
    churn_data["TenureGroup"] = pd.cut(
        churn_data["tenure"], bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6", "7-12", "13-24", "25-48", "49-72"]
    )
    churn_data.to_csv(os.path.join(OUT_DIR, "churn_data.csv"), index=False)

    # 2. Scored customers (model-ready table)
    scored = clean[["customerID"]].copy()
    scored["ChurnProbability"] = proba
    scored["PredictedChurn"] = (proba >= 0.5).astype(int)
    scored["RiskSegment"] = scored["ChurnProbability"].apply(risk_segment)
    scored["ActualChurn"] = (raw["Churn"] == "Yes").astype(int)
    scored.to_csv(os.path.join(OUT_DIR, "scored_customers.csv"), index=False)

    # 3. SHAP feature importance
    shap_imp = pd.read_csv(os.path.join(REPORT_DIR, "shap", "shap_importance.csv"))
    shap_imp.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"), index=False)

    # 4. Model metrics (flattened to single row for a Power BI card visual)
    with open(os.path.join(REPORT_DIR, "metrics", "metrics.json")) as f:
        metrics = json.load(f)
    flat_metrics = {k: v for k, v in metrics.items() if k != "best_params"}
    pd.DataFrame([flat_metrics]).to_csv(os.path.join(OUT_DIR, "model_metrics.csv"), index=False)

    print(f"Power BI-ready CSVs written to: {os.path.abspath(OUT_DIR)}")
    for f in os.listdir(OUT_DIR):
        print(f"  - {f}")


if __name__ == "__main__":
    main()
