"""
generate_data.py
----------------
Generates a realistic synthetic telecom customer dataset for the churn
prediction pipeline. Mirrors the structure of the widely-used
"Telco Customer Churn" dataset (tenure, monthly charges, contract type,
services subscribed, etc.) so the rest of the pipeline (EDA, feature
engineering, modeling) runs end-to-end without requiring an external
download.

Usage:
    python src/generate_data.py --n 5000 --out data/telecom_churn.csv
"""
import argparse
import numpy as np
import pandas as pd


def generate_telecom_churn_data(n=5000, seed=42):
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{i:06d}" for i in range(n)]
    tenure_months = rng.integers(0, 73, size=n)  # 0-72 months
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20]
    )
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n, p=[0.35, 0.45, 0.20]
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n,
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n, p=[0.6, 0.4])
    partner = rng.choice(["Yes", "No"], size=n)
    dependents = rng.choice(["Yes", "No"], size=n, p=[0.3, 0.7])
    senior_citizen = rng.choice([0, 1], size=n, p=[0.84, 0.16])

    online_security = rng.choice(["Yes", "No", "No internet service"], size=n)
    tech_support = rng.choice(["Yes", "No", "No internet service"], size=n)
    streaming_tv = rng.choice(["Yes", "No", "No internet service"], size=n)

    base_monthly = rng.normal(65, 20, size=n)
    fiber_bonus = np.where(internet_service == "Fiber optic", 25, 0)
    monthly_charges = np.clip(base_monthly + fiber_bonus, 18, 130)

    # total charges roughly tenure * monthly + noise, with some early-churn zeros
    total_charges = np.clip(
        monthly_charges * tenure_months + rng.normal(0, 50, size=n), 0, None
    )

    usage_ratio = np.clip(rng.normal(0.6, 0.2, size=n), 0.05, 1.2)  # data/plan usage
    num_support_calls = rng.poisson(1.5, size=n)

    # ---- Churn probability model (ground truth signal for the ML task) ----
    logit = (
        -1.8
        + 2.6 * (contract_type == "Month-to-month")
        + 1.1 * (internet_service == "Fiber optic")
        + 0.9 * (payment_method == "Electronic check")
        - 0.06 * tenure_months
        + 0.028 * (monthly_charges - 65)
        + 0.55 * num_support_calls
        - 0.9 * (tech_support == "Yes")
        - 0.7 * (online_security == "Yes")
        + 0.5 * (senior_citizen == 1)
        - 1.0 * (partner == "Yes")
        + rng.normal(0, 0.10, size=n)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n) < churn_prob).astype(int)
    churn_label = np.where(churn == 1, "Yes", "No")

    # tenure bucket feature (used later in feature engineering step)
    tenure_bucket = pd.cut(
        tenure_months,
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6mo", "7-12mo", "13-24mo", "25-48mo", "49-72mo"],
    )

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure_months": tenure_months,
            "tenure_bucket": tenure_bucket,
            "contract_type": contract_type,
            "internet_service": internet_service,
            "online_security": online_security,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges.round(2),
            "total_charges": total_charges.round(2),
            "usage_ratio": usage_ratio.round(3),
            "num_support_calls": num_support_calls,
            "churn": churn_label,
        }
    )
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--out", type=str, default="data/telecom_churn.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate_telecom_churn_data(n=args.n, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"Generated {len(df)} rows -> {args.out}")
    print(f"Churn rate: {(df['churn'] == 'Yes').mean():.2%}")
