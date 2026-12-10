"""Clean the IBM Telco Customer Churn data and split it into train and test sets.

Source: IBM sample dataset (also on Kaggle as blastchar/telco-customer-churn)
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

Input:  data/telco_churn_raw.csv
Output: data/train.csv (80%) and data/test.csv (20%), stratified by Churn
        so both sets have the same churn rate (~26.5%).

Usage:
    pip install pandas scikit-learn
    python split_data.py
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).parent / "data"
RAW = DATA_DIR / "telco_churn_raw.csv"
TARGET = "Churn"
TEST_SIZE = 0.20
SEED = 42  # fixed so the split is reproducible


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and known data issues; fail loudly on anything unexpected."""
    if df.empty or TARGET not in df.columns:
        raise ValueError(f"Expected a non-empty table with a '{TARGET}' column.")
    if df["customerID"].duplicated().any():
        raise ValueError("Duplicate customerID values found.")
    unexpected = set(df[TARGET].unique()) - {"Yes", "No"}
    if unexpected:
        raise ValueError(f"Unexpected Churn labels: {unexpected}")

    df = df.copy()
    # TotalCharges is blank for 11 customers with tenure 0 (no bill yet) -> 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank = df["TotalCharges"].isna()
    if (df.loc[blank, "tenure"] != 0).any():
        raise ValueError("Blank TotalCharges for a customer with tenure > 0.")
    df.loc[blank, "TotalCharges"] = 0.0
    return df


def main():
    df = clean(pd.read_csv(RAW))
    train, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=SEED, stratify=df[TARGET]
    )
    train.to_csv(DATA_DIR / "train.csv", index=False)
    test.to_csv(DATA_DIR / "test.csv", index=False)

    rate = lambda d: (d[TARGET] == "Yes").mean()
    print(f"Total: {len(df):,}  Train: {len(train):,}  Test: {len(test):,}")
    print(f"Churn rate  train: {rate(train):.3f}  test: {rate(test):.3f}")
    print(f"Customers in both sets: {len(set(train.customerID) & set(test.customerID))}")


if __name__ == "__main__":
    main()
