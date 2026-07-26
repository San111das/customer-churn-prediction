# Customer Churn Prediction & Segmentation

An end-to-end machine learning pipeline that predicts customer churn for a
telecom-style business and segments customers into actionable risk cohorts.

Built with: **Python · scikit-learn · XGBoost · SHAP · Pandas · Matplotlib · Seaborn**

## Overview

Customer churn is one of the most direct levers on recurring revenue for any
subscription business. This project builds a complete pipeline that:

1. **Explores** a telecom customer dataset (tenure, contract type, billing,
   service usage) to understand churn drivers
2. **Engineers features** — tenure buckets, usage ratios, spend-per-month,
   protection-bundle flags — that capture behavioral signal beyond raw columns
3. **Trains and compares** Logistic Regression, Random Forest, and XGBoost
   classifiers
4. **Explains predictions** using SHAP to surface which features actually
   drive churn risk, for a non-technical stakeholder audience
5. **Segments customers** with K-Means clustering into at-risk cohorts for
   targeted retention campaigns
6. **Visualizes** everything in a stakeholder-ready dashboard

## Results

| Model | AUC-ROC |
|---|---|
| Logistic Regression | 0.869 |
| Random Forest | 0.869 |
| **XGBoost (best)** | **0.884** |

XGBoost was selected as the production model based on holdout AUC-ROC.
Full classification report and per-segment churn rates are saved to
[`outputs/metrics.json`](outputs/metrics.json) and
[`outputs/segment_summary.csv`](outputs/segment_summary.csv) after running
the pipeline.

### Key churn drivers (from SHAP analysis)
- **Contract type** — month-to-month customers churn at dramatically higher
  rates than 1-2 year contract holders
- **Tech support / online security subscriptions** — customers *without*
  these add-ons are significantly more likely to churn
- **Number of support calls** — a strong leading indicator; customers with
  2+ calls in recent history show elevated churn risk
- **Payment method** — electronic check users show higher churn than
  automatic bank transfer / credit card users

### Customer segments
K-Means clustering (k=4) on tenure, monthly charges, usage ratio, and support
call volume produces four cohorts ranked by churn rate — from a
high-risk "new, high-support-need" segment to a low-risk "long-tenure,
low-touch" segment. See `outputs/customer_segments.png` for the visual
breakdown and `outputs/segment_summary.csv` for the numeric summary used to
brief a retention team.

## Project structure

```
customer-churn-prediction/
├── data/
│   └── telecom_churn.csv        # generated dataset (see below)
├── src/
│   ├── generate_data.py         # synthetic telecom dataset generator
│   ├── features.py              # feature engineering + encoding
│   ├── train.py                 # training, evaluation, SHAP, segmentation
│   └── dashboard.py             # stakeholder-facing visual dashboard
├── outputs/                      # generated plots + metrics (created on run)
├── requirements.txt
└── README.md
```

## A note on the dataset

This repository ships with a **data generator** (`src/generate_data.py`)
that produces a realistic synthetic telecom-churn dataset with the same
structure and behavioral signal as the widely-used Telco Customer Churn
dataset (tenure, contract type, billing method, service add-ons, support
call volume). This keeps the project fully reproducible and runnable
end-to-end without depending on an external download or licensing
restrictions. To use a real dataset instead, drop a CSV with matching
column names into `data/` and skip the generation step — the rest of the
pipeline is dataset-agnostic.

## Getting started

```bash
git clone https://github.com/San111das/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt

# 1. Generate the dataset
python src/generate_data.py --n 8000 --out data/telecom_churn.csv

# 2. Train models, evaluate, segment customers, generate SHAP plots
python src/train.py --data data/telecom_churn.csv

# 3. Build the stakeholder dashboard
python src/dashboard.py --data data/telecom_churn.csv
```

All plots and metrics are written to `outputs/`.

## Techniques used

- **EDA & feature engineering**: tenure bucketing, spend-per-tenure ratio,
  support-call intensity, service-bundle flags
- **Modeling**: Logistic Regression (baseline), Random Forest, XGBoost with
  tuned depth/learning rate
- **Evaluation**: AUC-ROC comparison, precision/recall/F1 classification
  report on a stratified holdout split
- **Explainability**: SHAP `TreeExplainer` summary plots for feature
  importance and directionality
- **Unsupervised segmentation**: K-Means clustering on standardized
  behavioral features to define retention-actionable cohorts

## Future improvements

- Hyperparameter tuning via Bayesian optimization (Optuna)
- Time-aware validation (rolling-window backtesting) instead of a single
  holdout split, to better reflect production drift
- Cost-sensitive threshold tuning based on retention-offer economics rather
  than a fixed 0.5 probability cutoff

---
**Author:** Sayanta Kumar Das · [LinkedIn](https://linkedin.com/in/sayanta-kumar-das-617122174)
