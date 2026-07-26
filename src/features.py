"""
features.py
-----------
Feature engineering utilities for the churn prediction pipeline.
Builds tenure buckets, usage ratios, and encodes categorical columns.
"""
import pandas as pd
from sklearn.preprocessing import LabelEncoder


CATEGORICAL_COLS = [
    "partner",
    "dependents",
    "tenure_bucket",
    "contract_type",
    "internet_service",
    "online_security",
    "tech_support",
    "streaming_tv",
    "paperless_billing",
    "payment_method",
]

NUMERIC_COLS = [
    "senior_citizen",
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "usage_ratio",
    "num_support_calls",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds derived features on top of the raw dataset."""
    df = df.copy()

    # Average revenue per month of tenure (proxy for customer value)
    df["avg_monthly_spend"] = df["total_charges"] / df["tenure_months"].replace(0, 1)

    # Support-call intensity relative to tenure
    df["support_calls_per_month"] = df["num_support_calls"] / df[
        "tenure_months"
    ].replace(0, 1)

    # Binary flags for "has protective services" bundle
    df["has_protection_bundle"] = (
        (df["online_security"] == "Yes") & (df["tech_support"] == "Yes")
    ).astype(int)

    return df


def encode_categoricals(df: pd.DataFrame, cols=None):
    """Label-encodes categorical columns; returns encoded df + fitted encoders."""
    cols = cols or CATEGORICAL_COLS
    df = df.copy()
    encoders = {}
    for col in cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    return df, encoders


def build_model_frame(df: pd.DataFrame):
    """Full feature pipeline: engineer -> encode -> select model matrix."""
    df = engineer_features(df)
    df, encoders = encode_categoricals(df)

    feature_cols = (
        NUMERIC_COLS
        + CATEGORICAL_COLS
        + ["avg_monthly_spend", "support_calls_per_month", "has_protection_bundle"]
    )
    X = df[feature_cols]
    y = (df["churn"] == "Yes").astype(int) if "churn" in df.columns else None
    return X, y, encoders, feature_cols
