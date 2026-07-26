"""
train.py
--------
End-to-end churn prediction pipeline:
  1. Load data
  2. Feature engineering + encoding
  3. Train/test split
  4. Train Logistic Regression, Random Forest, XGBoost
  5. Evaluate with AUC-ROC (report best model)
  6. K-Means customer segmentation on churn-risk cohorts
  7. SHAP feature importance for the best model
  8. Save plots + metrics to outputs/

Usage:
    python src/train.py --data data/telecom_churn.csv
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import build_model_frame

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def train_models(X_train, X_test, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        results[name] = auc
        fitted[name] = model
        print(f"{name}: AUC-ROC = {auc:.4f}")

    return fitted, results


def plot_roc_curves(fitted, X_test, y_test, out_path):
    plt.figure(figsize=(7, 6))
    for name, model in fitted.items():
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Churn Prediction Models")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def segment_customers(df, X, out_path):
    """K-Means clustering into at-risk cohorts using key numeric features."""
    seg_features = X[
        ["tenure_months", "monthly_charges", "usage_ratio", "num_support_calls"]
    ]
    scaler = StandardScaler()
    seg_scaled = scaler.fit_transform(seg_features)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(seg_scaled)
    df = df.copy()
    df["segment"] = clusters

    summary = (
        df.groupby("segment")
        .agg(
            avg_tenure=("tenure_months", "mean"),
            avg_monthly_charges=("monthly_charges", "mean"),
            avg_support_calls=("num_support_calls", "mean"),
            churn_rate=("churn", lambda s: (s == "Yes").mean()),
            n_customers=("customer_id", "count"),
        )
        .round(2)
        .sort_values("churn_rate", ascending=False)
    )
    print("\nCustomer segments (sorted by churn rate):")
    print(summary)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=df["tenure_months"],
        y=df["monthly_charges"],
        hue=df["segment"],
        palette="viridis",
        alpha=0.6,
    )
    plt.title("Customer Segments: Tenure vs Monthly Charges")
    plt.xlabel("Tenure (months)")
    plt.ylabel("Monthly Charges ($)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    return summary


def shap_importance(model, X_train, X_test, feature_cols, out_path, sample=300):
    explainer = shap.TreeExplainer(model)
    X_sample = X_test.sample(min(sample, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(X_sample)

    plt.figure()
    shap.summary_plot(shap_values, X_sample, feature_names=feature_cols, show=False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main(data_path):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.read_csv(data_path)

    X, y, encoders, feature_cols = build_model_frame(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    fitted, auc_results = train_models(X_train, X_test, y_train, y_test)
    best_name = max(auc_results, key=auc_results.get)
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name} (AUC-ROC = {auc_results[best_name]:.4f})")

    print("\nClassification report (best model):")
    y_pred = best_model.predict(X_test)
    print(classification_report(y_test, y_pred))

    plot_roc_curves(fitted, X_test, y_test, os.path.join(OUTPUT_DIR, "roc_curves.png"))

    seg_summary = segment_customers(
        df, X, os.path.join(OUTPUT_DIR, "customer_segments.png")
    )
    seg_summary.to_csv(os.path.join(OUTPUT_DIR, "segment_summary.csv"))

    if best_name in ("Random Forest", "XGBoost"):
        shap_importance(
            best_model,
            X_train,
            X_test,
            feature_cols,
            os.path.join(OUTPUT_DIR, "shap_summary.png"),
        )

    metrics = {
        "auc_scores": auc_results,
        "best_model": best_name,
    }
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nAll outputs saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/telecom_churn.csv")
    args = parser.parse_args()
    main(args.data)
