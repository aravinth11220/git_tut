"""
streamlit_app.py
-----------------
Customer Churn Prediction Dashboard (Streamlit).

Tabs:
  1. Overview & EDA      - dataset summary + key churn drivers
  2. Model Performance   - metrics, confusion matrix, ROC curve
  3. Feature Importance  - SHAP summary / bar plots
  4. Predict Churn       - single-customer form + batch CSV upload, both
                            scored live with the trained XGBoost model

Run:
    streamlit run streamlit_app.py
"""

import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from feature_engineering import engineer_features  # noqa: E402

BASE_DIR = os.path.dirname(__file__)
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "customer_churn.csv")
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")
REPORT_DIR = os.path.join(BASE_DIR, "..", "reports")

st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    page_icon="📉",
    layout="wide",
)


# ----------------------------------------------------------------------
# Cached loaders
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "xgb_churn_model.joblib"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.joblib"))
    feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.joblib"))
    return model, encoders, feature_names


@st.cache_data
def load_metrics():
    with open(os.path.join(REPORT_DIR, "metrics", "metrics.json")) as f:
        return json.load(f)


@st.cache_data
def load_shap_importance():
    return pd.read_csv(os.path.join(REPORT_DIR, "shap", "shap_importance.csv"))


df = load_data()
model, encoders, feature_names = load_model_artifacts()
metrics = load_metrics()
shap_importance = load_shap_importance()

# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
st.sidebar.title("📉 Churn Dashboard")
st.sidebar.markdown(
    "An end-to-end **Customer Churn Prediction** dashboard powered by "
    "XGBoost + SHAP."
)
page = st.sidebar.radio(
    "Navigate",
    ["Overview & EDA", "Model Performance", "Feature Importance (SHAP)", "Predict Churn"],
)

st.sidebar.markdown("---")
st.sidebar.metric("Total Customers", f"{len(df):,}")
st.sidebar.metric("Overall Churn Rate", f"{(df['Churn'] == 'Yes').mean():.1%}")
st.sidebar.metric("Model ROC-AUC", f"{metrics['roc_auc']:.3f}")

# ----------------------------------------------------------------------
# PAGE 1 — Overview & EDA
# ----------------------------------------------------------------------
if page == "Overview & EDA":
    st.title("📊 Overview & Exploratory Data Analysis")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Customers", f"{len(df):,}")
    col2.metric("Churned", f"{(df['Churn'] == 'Yes').sum():,}")
    col3.metric("Avg. Monthly Charges", f"${df['MonthlyCharges'].mean():.2f}")
    col4.metric("Avg. Tenure (months)", f"{df['tenure'].mean():.1f}")

    st.markdown("### Filter the data")
    f1, f2, f3 = st.columns(3)
    contract_filter = f1.multiselect("Contract", df["Contract"].unique(), default=list(df["Contract"].unique()))
    internet_filter = f2.multiselect("Internet Service", df["InternetService"].unique(), default=list(df["InternetService"].unique()))
    senior_filter = f3.selectbox("Senior Citizen", ["All", "Yes", "No"])

    fdf = df[df["Contract"].isin(contract_filter) & df["InternetService"].isin(internet_filter)]
    if senior_filter != "All":
        fdf = fdf[fdf["SeniorCitizen"] == (1 if senior_filter == "Yes" else 0)]

    st.markdown(f"**{len(fdf):,} customers** match the current filters "
                f"(churn rate: {(fdf['Churn'] == 'Yes').mean():.1%})")

    c1, c2 = st.columns(2)

    with c1:
        churn_counts = fdf["Churn"].value_counts().reset_index()
        churn_counts.columns = ["Churn", "Count"]
        fig = px.pie(churn_counts, names="Churn", values="Count", title="Churn Distribution",
                      color="Churn", color_discrete_map={"Yes": "#d62728", "No": "#2ca02c"}, hole=0.4)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        rate = fdf.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean()).reset_index()
        rate.columns = ["Contract", "ChurnRate"]
        fig = px.bar(rate, x="Contract", y="ChurnRate", title="Churn Rate by Contract Type",
                      color="ChurnRate", color_continuous_scale="Reds")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        fig = px.histogram(fdf, x="tenure", color="Churn", barmode="overlay", nbins=24,
                            title="Tenure Distribution by Churn",
                            color_discrete_map={"Yes": "#d62728", "No": "#2ca02c"})
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        fig = px.box(fdf, x="Churn", y="MonthlyCharges", color="Churn", title="Monthly Charges vs Churn",
                      color_discrete_map={"Yes": "#d62728", "No": "#2ca02c"})
        st.plotly_chart(fig, use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        rate = fdf.groupby("InternetService")["Churn"].apply(lambda s: (s == "Yes").mean()).reset_index()
        rate.columns = ["InternetService", "ChurnRate"]
        fig = px.bar(rate, x="InternetService", y="ChurnRate", title="Churn Rate by Internet Service",
                      color="ChurnRate", color_continuous_scale="Oranges")
        st.plotly_chart(fig, use_container_width=True)

    with c6:
        rate = fdf.groupby("PaymentMethod")["Churn"].apply(lambda s: (s == "Yes").mean()).reset_index()
        rate.columns = ["PaymentMethod", "ChurnRate"]
        fig = px.bar(rate, x="ChurnRate", y="PaymentMethod", orientation="h",
                      title="Churn Rate by Payment Method", color="ChurnRate", color_continuous_scale="Purples")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("🔍 View raw data sample"):
        st.dataframe(fdf.head(100), use_container_width=True)

# ----------------------------------------------------------------------
# PAGE 2 — Model Performance
# ----------------------------------------------------------------------
elif page == "Model Performance":
    st.title("🎯 Model Performance — XGBoost (tuned)")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    m2.metric("Precision", f"{metrics['precision']:.3f}")
    m3.metric("Recall", f"{metrics['recall']:.3f}")
    m4.metric("F1-score", f"{metrics['f1']:.3f}")
    m5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

    c1, c2 = st.columns(2)
    with c1:
        st.image(os.path.join(REPORT_DIR, "metrics", "confusion_matrix.png"), caption="Confusion Matrix")
    with c2:
        st.image(os.path.join(REPORT_DIR, "metrics", "roc_curve.png"), caption="ROC Curve")

    st.markdown("### Best hyperparameters (RandomizedSearchCV)")
    st.json(metrics["best_params"])
    st.markdown(f"**Best 5-fold CV ROC-AUC during tuning:** {metrics['best_cv_roc_auc']:.4f}")

# ----------------------------------------------------------------------
# PAGE 3 — Feature Importance (SHAP)
# ----------------------------------------------------------------------
elif page == "Feature Importance (SHAP)":
    st.title("🧠 Feature Importance — SHAP")

    st.markdown(
        "SHAP (SHapley Additive exPlanations) values show how much each "
        "feature pushes a prediction toward or away from **churn**."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.image(os.path.join(REPORT_DIR, "shap", "shap_bar.png"), caption="Mean |SHAP value| per feature")
    with c2:
        st.image(os.path.join(REPORT_DIR, "shap", "shap_summary.png"), caption="SHAP summary (beeswarm) plot")

    st.markdown("### Top drivers of churn")
    fig = px.bar(
        shap_importance.head(15).sort_values("mean_abs_shap"),
        x="mean_abs_shap", y="feature", orientation="h",
        title="Top 15 Features by Mean |SHAP Value|",
        color="mean_abs_shap", color_continuous_scale="Tealgrn",
    )
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------
# PAGE 4 — Predict Churn
# ----------------------------------------------------------------------
elif page == "Predict Churn":
    st.title("🔮 Predict Customer Churn")

    tab1, tab2 = st.tabs(["Single Customer", "Batch (CSV upload)"])

    # ---------------- Single customer form ----------------
    with tab1:
        st.markdown("Fill in the customer's profile to get a real-time churn prediction.")

        with st.form("single_customer_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                gender = st.selectbox("Gender", ["Male", "Female"])
                senior = st.selectbox("Senior Citizen", ["No", "Yes"])
                partner = st.selectbox("Partner", ["No", "Yes"])
                dependents = st.selectbox("Dependents", ["No", "Yes"])
                tenure = st.slider("Tenure (months)", 0, 72, 12)
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            with c2:
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
                internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
                online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
                online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
                device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            with c3:
                tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
                streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
                streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment_method = st.selectbox(
                    "Payment Method",
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                )
                monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 130.0, 65.0)

            total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, float(monthly_charges * max(tenure, 1)))
            submitted = st.form_submit_button("Predict Churn")

        if submitted:
            row = pd.DataFrame([{
                "customerID": "TEMP-0001",
                "gender": gender,
                "SeniorCitizen": 1 if senior == "Yes" else 0,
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
            }])

            X, _, _ = engineer_features(row, encoders=encoders, fit=False)
            X = X[feature_names]  # ensure column order

            proba = model.predict_proba(X)[0, 1]
            pred = "Churn" if proba >= 0.5 else "No Churn"

            colA, colB = st.columns([1, 2])
            with colA:
                st.metric("Churn Probability", f"{proba:.1%}")
                if pred == "Churn":
                    st.error(f"⚠️ Prediction: **{pred}**")
                else:
                    st.success(f"✅ Prediction: **{pred}**")

            with colB:
                st.markdown("#### Why? (SHAP waterfall for this customer)")
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X)
                fig, ax = plt.subplots(figsize=(8, 5))
                shap.plots._waterfall.waterfall_legacy(
                    explainer.expected_value, shap_values[0], feature_names=feature_names, show=False
                )
                st.pyplot(fig)
                plt.close(fig)

    # ---------------- Batch CSV upload ----------------
    with tab2:
        st.markdown(
            "Upload a CSV with the **same columns as the training data** "
            "(see `data/customer_churn.csv` for the schema) to score multiple customers at once."
        )
        uploaded = st.file_uploader("Upload CSV", type=["csv"])

        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            X, _, _ = engineer_features(batch_df, encoders=encoders, fit=False)
            X = X[feature_names]

            proba = model.predict_proba(X)[:, 1]
            batch_df["churn_probability"] = proba
            batch_df["predicted_churn"] = (proba >= 0.5).astype(int)
            batch_df["predicted_churn"] = batch_df["predicted_churn"].map({1: "Yes", 0: "No"})

            st.success(f"Scored {len(batch_df):,} customers.")
            st.dataframe(
                batch_df.sort_values("churn_probability", ascending=False).head(50),
                use_container_width=True,
            )

            csv = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download scored CSV", csv, "scored_customers.csv", "text/csv")

            fig = px.histogram(batch_df, x="churn_probability", nbins=30,
                                title="Distribution of Predicted Churn Probabilities")
            st.plotly_chart(fig, use_container_width=True)
