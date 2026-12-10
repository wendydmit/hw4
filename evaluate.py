"""Train the churn models and compare them with non-AI baselines on the test set.

Approaches compared (all scored on the 1,409 held-out test customers):
  - "Predict nobody churns" (trivial baseline)
  - Rule: flag every month-to-month customer (non-AI baseline)
  - Logistic regression (chosen model)
  - Gradient boosting (alternative model)

Models are trained on data/train.csv only and use the default 0.5 cutoff
(no tuning on the test set).

Usage (after split_data.py):
    python evaluate.py
Writes results/model_comparison.csv and figures/model_comparison.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA, RESULTS, FIGURES = ROOT / "data", ROOT / "results", ROOT / "figures"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
DROP = ["customerID", "Churn"]
CUTOFF = 0.5
SEED = 0

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"


def load():
    for name in ("train.csv", "test.csv"):
        if not (DATA / name).exists():
            raise FileNotFoundError(f"data/{name} not found - run split_data.py first.")
    train, test = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
    if "Churn" not in train.columns or "Churn" not in test.columns:
        raise ValueError("Both files need a 'Churn' column.")
    return train, test


def make_model(estimator, columns):
    cat = [c for c in columns if c not in NUMERIC + DROP]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),  # unseen categories -> ignored
        ("num", StandardScaler(), NUMERIC),
    ])
    return make_pipeline(pre, estimator)


def metrics(name, y, score, flagged):
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    return {
        "approach": name,
        "auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "precision": precision_score(y, flagged, zero_division=0),
        "recall": recall_score(y, flagged),
        "accuracy": accuracy_score(y, flagged),
        "flagged": int(tp + fp), "churners_caught": int(tp),
        "churners_missed": int(fn), "false_alarms": int(fp),
    }


def plot(table):
    rows = table.set_index("approach").loc[
        ["Rule: flag month-to-month", "Logistic regression", "Gradient boosting"]]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.36
    for i, (col, label, color) in enumerate([("precision", "Precision (flagged customers who left)", BLUE),
                                              ("recall", "Recall (leavers who were caught)", ORANGE)]):
        bars = ax.bar(x + (i - 0.5) * w, rows[col] * 100, w - 0.03, color=color, label=label)
        for b, v in zip(bars, rows[col]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{v:.0%}",
                    ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, ["Rule:\nflag month-to-month", "Logistic regression", "Gradient boosting"], color=TEXT)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% (test set, n = 1,409)", color=TEXT_2)
    ax.set_title("Precision and recall on held-out test customers (cutoff 0.5)",
                 loc="left", fontweight="bold", color=TEXT, fontsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=TEXT_2)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison.png", dpi=200)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    train, test = load()
    y_train = train["Churn"].eq("Yes").astype(int)
    y_test = test["Churn"].eq("Yes").astype(int)

    rows = []
    none = np.zeros(len(test))
    rows.append(metrics("Predict nobody churns", y_test, none, none))
    rule = test["Contract"].eq("Month-to-month").astype(int)
    rows.append(metrics("Rule: flag month-to-month", y_test, rule, rule))

    models = {
        "Logistic regression": LogisticRegression(max_iter=2000),
        "Gradient boosting": HistGradientBoostingClassifier(
            random_state=SEED, max_iter=200, learning_rate=0.05, max_depth=3),
    }
    for name, est in models.items():
        model = make_model(est, train.columns).fit(train, y_train)
        score = model.predict_proba(test)[:, 1]
        rows.append(metrics(name, y_test, score, (score >= CUTOFF).astype(int)))

    table = pd.DataFrame(rows)
    table.round(4).to_csv(RESULTS / "model_comparison.csv", index=False)
    plot(table)
    with pd.option_context("display.width", 200):
        print(table.round(3).to_string(index=False))
    print(f"\nTest customers: {len(test):,}  Churners: {int(y_test.sum())}")


if __name__ == "__main__":
    main()
