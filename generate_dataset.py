"""
generate_dataset.py
--------------------
Generates a realistic synthetic Telecom Customer Churn dataset.

The dataset mimics the structure of the well-known IBM Telco Customer Churn
dataset but is fully synthetic (no licensing/PII concerns) and is generated
with controllable churn drivers so that EDA, feature engineering and model
training all produce meaningful, explainable results.

Run:
    python generate_dataset.py
Output:
    customer_churn.csv  (saved in the same folder)
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_CUSTOMERS = 7000


def generate_customer_churn_data(n=N_CUSTOMERS, seed=RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # ---------------------------------------------------------------
    # Demographics
    # ---------------------------------------------------------------
    customer_id = [f"CUST-{100000 + i}" for i in range(n)]
    gender = rng.choice(["Male", "Female"], size=n)
    senior_citizen = rng.choice([0, 1], size=n, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n, p=[0.30, 0.70])

    # ---------------------------------------------------------------
    # Account information
    # ---------------------------------------------------------------
    tenure = rng.integers(0, 73, size=n)  # months with the company (0-72)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.24, 0.21]
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # ---------------------------------------------------------------
    # Services
    # ---------------------------------------------------------------
    phone_service = rng.choice(["Yes", "No"], size=n, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n, p=[0.42, 0.58]),
    )

    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n, p=[0.34, 0.44, 0.22]
    )

    def add_on(p_yes=0.5):
        return np.where(
            internet_service == "No",
            "No internet service",
            rng.choice(["Yes", "No"], size=n, p=[p_yes, 1 - p_yes]),
        )

    online_security = add_on(0.35)
    online_backup = add_on(0.40)
    device_protection = add_on(0.40)
    tech_support = add_on(0.35)
    streaming_tv = add_on(0.45)
    streaming_movies = add_on(0.45)

    # ---------------------------------------------------------------
    # Charges
    # ---------------------------------------------------------------
    base_charge = np.full(n, 18.0)
    base_charge += np.where(phone_service == "Yes", rng.normal(5, 1.5, n), 0)
    base_charge += np.where(internet_service == "DSL", rng.normal(20, 3, n), 0)
    base_charge += np.where(internet_service == "Fiber optic", rng.normal(45, 6, n), 0)

    for addon in [
        online_security,
        online_backup,
        device_protection,
        tech_support,
        streaming_tv,
        streaming_movies,
    ]:
        base_charge += np.where(addon == "Yes", rng.normal(5, 1, n), 0)

    monthly_charges = np.clip(base_charge + rng.normal(0, 2, n), 18, 130).round(2)

    # total charges roughly = monthly_charges * tenure with some noise,
    # and a minimum of monthly_charges for very new customers
    total_charges = monthly_charges * np.maximum(tenure, 1) * rng.uniform(0.95, 1.05, n)
    total_charges = np.where(tenure == 0, monthly_charges, total_charges).round(2)

    # ---------------------------------------------------------------
    # Churn target - driven by a logistic combination of risk factors
    # ---------------------------------------------------------------
    risk_score = (
        -2.3
        + 2.4 * (contract == "Month-to-month")
        + 0.9 * (internet_service == "Fiber optic")
        + 0.8 * (payment_method == "Electronic check")
        - 0.04 * tenure
        + 0.01 * (monthly_charges - 65)
        + 0.6 * (tech_support == "No")
        + 0.5 * (online_security == "No")
        + 0.3 * senior_citizen
        - 0.4 * (partner == "Yes")
        - 0.3 * (dependents == "Yes")
        + 0.5 * (paperless_billing == "Yes")
    )

    prob_churn = 1 / (1 + np.exp(-risk_score))
    churn_draw = rng.uniform(0, 1, n)
    churn = np.where(churn_draw < prob_churn, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": customer_id,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )

    # Introduce a small amount of realistic missingness in TotalCharges
    missing_idx = rng.choice(df.index, size=int(0.005 * n), replace=False)
    df.loc[missing_idx, "TotalCharges"] = np.nan

    return df


if __name__ == "__main__":
    df = generate_customer_churn_data()
    out_path = "customer_churn.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(f"Churn rate: {(df['Churn'] == 'Yes').mean():.2%}")
    print(df.head())
