# FinFlow — AI-Powered Alternative Credit Scoring for Malaysian SMEs

A Big Data Analytics project that simulates and analyses transaction-level financial data for
Malaysian small and medium enterprises (SMEs), then builds a machine learning pipeline that
scores SME creditworthiness as an alternative to traditional bank credit checks. Built as an
assignment for the Big Data Analytics course (IB4208E).

## Problem

Malaysian SMEs are frequently rejected for financing by traditional banks due to insufficient
documentation, thin credit history, or lack of collateral — even when their underlying cash flow
is healthy. This project explores whether transaction-level behavioural data (revenue trends,
payment consistency, repeat customer rate, seasonal patterns) can be used to build a fairer,
data-driven alternative credit score.

## What's in this repo

| Notebook | Purpose |
|---|---|
| `FinFlow_Section1_Dataset.ipynb` | Synthetic Big Data generation — 6,000 transaction records across 300+ SMEs over 2020–2024, demonstrating Volume, Velocity, Variety, Veracity and Value (the Big Data 5Vs) |
| `FinFlow_Section2_Visualisations.ipynb` | Exploratory analysis and KPI charts (revenue trends, credit distribution by sector, cash flow patterns) |
| `FinFlow_Section3_MachineLearning.ipynb` | Feature engineering and regression models (Linear Regression, Random Forest) to predict monthly revenue, plus a 2025 forecast and residual analysis |
| `FinFlow_Section_MarketResearch.ipynb` | Market-sizing charts on the Malaysian SME financing landscape (financing gap, rejection reasons, fintech competitor growth, geographic opportunity) |
| `finflow_dashboard.ipynb` | An interactive Dash/Plotly dashboard for exploring the dataset (revenue KPIs, credit scores, filters by sector/state) |

```
FinFlow_BigData/
├── FinFlow_Section1_Dataset.ipynb
├── FinFlow_Section2_Visualisations.ipynb
├── FinFlow_Section3_MachineLearning.ipynb
├── FinFlow_Section_MarketResearch.ipynb
├── finflow_dashboard.ipynb
├── finflow_dataset.csv          # generated dataset (6,000 rows x 18 columns)
├── charts/                      # exported chart images used in the notebooks/report
├── models/                      # trained model artifacts (.pkl)
├── requirements.txt
└── README.md
```

## Dataset

`finflow_dataset.csv` — 6,000 synthetic SME transaction records (2020–2024), 18 columns
including business type, state, monthly revenue, cash flow consistency score, late payment
count, repeat customer rate, loan amount applied, FinFlow credit score, loan approval outcome,
and repayment status.

## Modelling results

Three regression models were trained to predict monthly SME revenue from transaction
behaviour features:

| Model | R² | MAE (RM) | RMSE (RM) |
|---|---|---|---|
| Linear Regression | 0.192 | 11,100 | 14,300 |
| Random Forest | 0.759 | 5,700 | 7,100 |
| XGBoost | **0.797** | 5,700 | 7,200 |

XGBoost and Random Forest both clear the 0.75 R² threshold and substantially outperform the
linear baseline, indicating revenue behaviour is non-linear and better captured by tree-based
ensembles.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook
```

Open the notebooks in order (Section 1 → 2 → 3 → Market Research) to regenerate the dataset,
charts, and models from scratch. To launch the interactive dashboard, open
`finflow_dashboard.ipynb` in Jupyter and run all cells — it starts a local Dash server and
prints the URL to open in your browser.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, Seaborn, Dash, Plotly.

## Notes

- The dataset is synthetically generated for coursework purposes; figures are illustrative and
  not sourced from real SME financial records.
- Presentation/demo videos are excluded from this repo due to file size; see the assignment
  submission for the full walkthrough.
