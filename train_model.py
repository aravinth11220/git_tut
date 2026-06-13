"""
train_model.py
---------------
End-to-end training pipeline:

  1. Load raw data
  2. Feature engineering (src/feature_engineering.py)
  3. Train/test split (stratified)
  4. Hyperparameter tuning for XGBoost via RandomizedSearchCV
  5. Evaluation (accuracy, precision, recall, F1, ROC-AUC, confusion matrix)
  6. SHAP feature importance (summary + bar plots)
  7. Persist model, encoders, feature names and metrics to /models and /reports

Run from the `src/` folder:
    python train_model.py
"""

import json
import os
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import randint, uniform
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    ConfusionMatrixDisplay,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from feature_engineering import engineer_features

warnings.filterwarnings("ignore")

DATA_PATH = os.path.join("..", "data", "customer_churn.csv")
MODEL_DIR = os.path.join("..", "models")
REPORT_DIR = os.path.join("..", "reports")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.join(REPORT_DIR, "shap"), exist_ok=True)
os.makedirs(os.path.join(REPORT_DIR, "metrics"), exist_ok=True)

RANDOM_STATE = 42


def main():
    # ------------------------------------------------------------
    # 1. Load + 2. Feature engineering
    # ------------------------------------------------------------
    df = pd.read_csv(DATA_PATH)
    X, y, encoders = engineer_features(df, fit=True)
    feature_names = X.columns.tolist()

    print(f"Feature matrix shape: {X.shape}")
    print(f"Churn rate: {y.mean():.2%}")

    # ------------------------------------------------------------
    # 3. Train/test split
    # ------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Handle class imbalance via scale_pos_weight
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # ------------------------------------------------------------
    # 4. Hyperparameter tuning (RandomizedSearchCV)
    # ------------------------------------------------------------
    base_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        use_label_encoder=False,
        tree_method="hist",
    )

    param_dist = {
        "n_estimators": randint(100, 500),
        "max_depth": randint(3, 10),
        "learning_rate": uniform(0.01, 0.29),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.6, 0.4),
        "min_child_weight": randint(1, 10),
        "gamma": uniform(0, 0.5),
        "reg_alpha": uniform(0, 1),
        "reg_lambda": uniform(0.5, 1.5),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=40,
        scoring="roc_auc",
        cv=cv,
        verbose=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("\nRunning hyperparameter search (RandomizedSearchCV, 40 iters x 5-fold CV)...")
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    print("\nBest params:")
    print(json.dumps(search.best_params_, indent=2, default=float))
    print(f"Best CV ROC-AUC: {search.best_score_:.4f}")

    # ------------------------------------------------------------
    # 5. Evaluation
    # ------------------------------------------------------------
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "best_cv_roc_auc": search.best_score_,
        "best_params": search.best_params_,
    }

    print("\nTest set performance:")
    for k, v in metrics.items():
        if k not in ("best_params",):
            print(f"  {k}: {v:.4f}")

    print("\nClassification report:\n", classification_report(y_test, y_pred))

    # Confusion matrix plot
    plt.figure(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["No Churn", "Churn"], cmap="Blues"
    )
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "metrics", "confusion_matrix.png"), dpi=120)
    plt.close()

    # ROC curve
    plt.figure(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "metrics", "roc_curve.png"), dpi=120)
    plt.close()

    # ------------------------------------------------------------
    # 6. SHAP feature importance
    # ------------------------------------------------------------
    print("\nComputing SHAP values...")
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test)

    # Summary (beeswarm) plot
    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "shap", "shap_summary.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # Bar plot (mean |SHAP value|)
    plt.figure()
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "shap", "shap_bar.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # Save mean abs SHAP values as a table too (for dashboards / Power BI)
    shap_importance = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_importance.to_csv(os.path.join(REPORT_DIR, "shap", "shap_importance.csv"), index=False)
    print("\nTop 10 features by mean |SHAP|:")
    print(shap_importance.head(10).to_string(index=False))

    # ------------------------------------------------------------
    # 7. Persist artifacts
    # ------------------------------------------------------------
    joblib.dump(best_model, os.path.join(MODEL_DIR, "xgb_churn_model.joblib"))
    joblib.dump(encoders, os.path.join(MODEL_DIR, "label_encoders.joblib"))
    joblib.dump(feature_names, os.path.join(MODEL_DIR, "feature_names.joblib"))

    with open(os.path.join(REPORT_DIR, "metrics", "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    # Predictions table for the dashboard / Power BI (test set)
    results_df = X_test.copy()
    results_df["actual_churn"] = y_test.values
    results_df["predicted_churn"] = y_pred
    results_df["churn_probability"] = y_proba
    results_df.to_csv(os.path.join(REPORT_DIR, "test_predictions.csv"), index=False)

    print(f"\nArtifacts saved to: {os.path.abspath(MODEL_DIR)} and {os.path.abspath(REPORT_DIR)}")


if __name__ == "__main__":
    main()
