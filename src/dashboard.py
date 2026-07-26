"""
dashboard.py
------------
Builds a multi-panel churn insights dashboard (Matplotlib + Seaborn)
summarizing churn probability distributions and cohort-level insights,
intended for a business-stakeholder-style presentation.

Usage:
    python src/dashboard.py --data data/telecom_churn.csv
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def build_dashboard(df: pd.DataFrame, out_path: str):
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Customer Churn Insights Dashboard", fontsize=16, fontweight="bold")

    # 1. Churn rate by contract type
    churn_by_contract = (
        df.groupby("contract_type")["churn"].apply(lambda s: (s == "Yes").mean())
    )
    sns.barplot(
        x=churn_by_contract.index, y=churn_by_contract.values, ax=axes[0, 0],
        palette="Reds_r",
    )
    axes[0, 0].set_title("Churn Rate by Contract Type")
    axes[0, 0].set_ylabel("Churn Rate")

    # 2. Monthly charges distribution by churn
    sns.kdeplot(
        data=df, x="monthly_charges", hue="churn", fill=True, ax=axes[0, 1],
        common_norm=False,
    )
    axes[0, 1].set_title("Monthly Charges Distribution by Churn Status")

    # 3. Tenure bucket churn rate
    churn_by_tenure = (
        df.groupby("tenure_bucket")["churn"].apply(lambda s: (s == "Yes").mean())
    )
    sns.barplot(
        x=churn_by_tenure.index, y=churn_by_tenure.values, ax=axes[1, 0],
        palette="Blues_r",
    )
    axes[1, 0].set_title("Churn Rate by Tenure Bucket")
    axes[1, 0].set_ylabel("Churn Rate")
    axes[1, 0].tick_params(axis="x", rotation=30)

    # 4. Support calls vs churn
    sns.boxplot(
        data=df, x="churn", y="num_support_calls", ax=axes[1, 1], palette="Set2"
    )
    axes[1, 1].set_title("Support Calls by Churn Status")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Dashboard saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/telecom_churn.csv")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.read_csv(args.data)
    build_dashboard(df, os.path.join(OUTPUT_DIR, "churn_dashboard.png"))
