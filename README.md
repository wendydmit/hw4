# Predicting Customer Churn (15.561 HW 4)

Predict which telecom customers are likely to cancel, and identify the factors linked to churn.

## Data
IBM Telco Customer Churn sample dataset: 7,043 customers, 19 features, `Churn` = Yes/No (26.5% Yes).
Source: <https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv>
(also on Kaggle as `blastchar/telco-customer-churn`). Saved as `data/telco_churn_raw.csv`.

## Reproduce
Tested with Python 3.9. From this folder:

```bash
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs the three steps below in order; you can also run them one at a time:

```bash
python split_data.py     # cleans data, writes data/train.csv (80%) and data/test.csv (20%), seed 42
python evaluate.py       # model vs. baseline: results/model_comparison.csv, figures/model_comparison.png
python risk_factors.py   # risk factors: results/*.csv and figures/*.png
```

All results are deterministic (fixed random seeds), so rerunning produces the same numbers shown on the webpage.


## Files
| File | What it does |
|---|---|
| `run_all.py` | Runs the full pipeline (the three scripts below) |
| `split_data.py` | Fixes 11 blank `TotalCharges` (tenure 0 -> 0), validates the data, stratified 80/20 split |
| `evaluate.py` | Trains logistic regression and gradient boosting on the training set; compares them with the month-to-month rule on the test set (cutoff 0.5) |
| `risk_factors.py` | Churn rate by group (train), logistic-regression odds ratios (train), permutation importance (test) |
| `index.html` | The project webpage (GitHub Pages) |
| `results/` | `model_comparison.csv`, `churn_rate_by_group.csv`, `odds_ratios.csv`, `permutation_importance.csv` |
| `figures/` | `model_comparison.png`, `churn_rate_by_group.png`, `odds_ratios.png`, `permutation_importance.png` |
