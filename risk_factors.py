"""Which customer factors are associated with churn?

Three complementary views, written to results/ (tables) and figures/ (charts):

1. Churn rate by group (training set only) - the raw, descriptive picture.
2. Logistic-regression odds ratios (fit on the training set) - the effect of
   each factor while holding the others fixed.
3. Permutation importance on the held-out test set - how much the model's
   AUC drops when one feature is shuffled, i.e. how much the model relies on it.

These are associations, not causes. Correlated features (e.g. tenure and
TotalCharges, r = 0.83; MonthlyCharges and the services that set it) split
their effect between them, so individual coefficients for those should not
be over-read.

Usage (after split_data.py):
    python risk_factors.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA, RESULTS, FIGURES = ROOT / "data", ROOT / "results", ROOT / "figures"
SEED = 42
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
DROP = ["customerID", "Churn"]

# Chart styling (validated reference palette, light mode)
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.titlelocation": "left",
})


def load():
    for name in ("train.csv", "test.csv"):
        if not (DATA / name).exists():
            raise FileNotFoundError(f"data/{name} not found - run split_data.py first.")
    train, test = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
    missing = (set(NUMERIC) | set(DROP)) - set(train.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    return train, test


def churn_rates(train):
    """Churn rate and size of every group of every categorical feature."""
    y = train["Churn"].eq("Yes")
    groups = {
        "Tenure (months)": pd.cut(train["tenure"], [-1, 6, 12, 24, 48, 72],
                                  labels=["0-6", "7-12", "13-24", "25-48", "49-72"]),
        "Monthly charges ($)": pd.cut(train["MonthlyCharges"], [0, 35, 70, 90, 120],
                                      labels=["<35", "35-70", "70-90", "90+"]),
    }
    for c in train.columns.drop(DROP + NUMERIC):
        groups[c] = train[c]
    rows = []
    for feature, values in groups.items():
        stats = y.groupby(values, observed=True).agg(["mean", "size"])
        for value, (rate, n) in stats.iterrows():
            rows.append({"feature": feature, "value": str(value),
                         "churn_rate": round(rate, 4), "n": int(n)})
    out = pd.DataFrame(rows)
    spread = out.groupby("feature")["churn_rate"].agg(lambda s: s.max() - s.min())
    out["feature_spread"] = out["feature"].map(spread).round(4)
    return out.sort_values(["feature_spread", "feature"], ascending=[False, True])


def fit_model(train):
    cat = [c for c in train.columns if c not in NUMERIC + DROP]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat),
        ("num", StandardScaler(), NUMERIC),
    ], verbose_feature_names_out=False)
    model = make_pipeline(pre, LogisticRegression(max_iter=5000))
    return model.fit(train, train["Churn"].eq("Yes").astype(int))


def odds_ratios(model):
    names = model[0].get_feature_names_out()
    coef = model[-1].coef_[0]
    out = pd.DataFrame({"term": names, "odds_ratio": np.exp(coef).round(3)})
    out["note"] = np.where(out["term"].isin(NUMERIC), "per 1 standard deviation", "vs. baseline group")
    return out.sort_values("odds_ratio", ascending=False)


def importance(model, test):
    y = test["Churn"].eq("Yes").astype(int)
    r = permutation_importance(model, test, y, scoring="roc_auc", n_repeats=20, random_state=SEED)
    out = pd.DataFrame({"feature": test.columns, "auc_drop_mean": r.importances_mean,
                        "auc_drop_std": r.importances_std})
    return out[~out["feature"].isin(DROP)].sort_values("auc_drop_mean", ascending=False).round(4)


def _style(ax, axis="x"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def plot_rates(rates, overall):
    panels = [("Tenure (months)", None), ("Contract", ["Month-to-month", "One year", "Two year"]),
              ("InternetService", ["Fiber optic", "DSL", "No"]),
              ("PaymentMethod", ["Electronic check", "Mailed check",
                                 "Bank transfer (automatic)", "Credit card (automatic)"])]
    titles = {"Tenure (months)": "Months as a customer", "InternetService": "Internet service",
              "PaymentMethod": "Payment method", "Contract": "Contract type"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    for ax, (feature, order) in zip(axes.flat, panels):
        sub = rates[rates["feature"] == feature].set_index("value")
        if order:
            sub = sub.loc[order]
        labels = [v.replace(" (automatic)", "\n(automatic)") for v in sub.index]
        bars = ax.bar(labels, sub["churn_rate"] * 100, color=BLUE, width=0.6)
        ax.axhline(overall * 100, color=TEXT_2, linestyle="--", linewidth=1)
        top = sub["churn_rate"].values.argmax()
        peak = bars[top]
        ax.text(peak.get_x() + peak.get_width() / 2, peak.get_height() + 1.5,
                f"{sub['churn_rate'].iloc[top]:.0%}", ha="center", va="bottom", color=TEXT)
        ax.set_title(titles[feature])
        ax.set_ylim(0, 62)
        ax.set_ylabel("Churn rate (%)")
        ax.tick_params(axis="x", labelsize=8.5)
        _style(ax, "y")
    fig.suptitle("Churn rate by customer group (training set, n = 5,634)",
                 x=0.01, ha="left", fontweight="bold", color=TEXT)
    fig.text(0.01, 0.005, f"Dashed line = overall churn rate ({overall:.1%}). "
             "Descriptive only: groups overlap (e.g. most fiber customers are month-to-month).",
             fontsize=8.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(FIGURES / "churn_rate_by_group.png", dpi=200)
    plt.close(fig)


def plot_odds(odds):
    # Drop the "No internet service" dummies: they duplicate InternetService_No.
    o = odds[~odds["term"].str.endswith("No internet service")]
    o = o[(np.log(o["odds_ratio"]).abs() > np.log(1.15))].sort_values("odds_ratio")
    pretty = (o["term"].str.replace("_", ": ", n=1)
              .str.replace("tenure", "Tenure (+1 SD)").str.replace("MonthlyCharges", "Monthly charges (+1 SD)")
              .str.replace("TotalCharges", "Total charges (+1 SD)").str.replace("SeniorCitizen: 1", "Senior citizen")
              .str.replace("InternetService", "Internet").str.replace("PaymentMethod", "Payment"))
    colors = np.where(o["odds_ratio"] > 1, ORANGE, BLUE)
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(o) + 1.6))
    ax.barh(pretty, np.log2(o["odds_ratio"]), color=colors, height=0.6)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set_xticks(np.log2(ticks), [f"{t:g}×" for t in ticks])
    ax.set_xlabel("Odds ratio for churn (log scale) — left: lower risk, right: higher risk")
    ax.set_title("Logistic regression odds ratios, holding other factors fixed")
    _style(ax, "x")
    fig.text(0.01, 0.005, "Effects with odds ratio between 0.87× and 1.15× omitted. Tenure, total and monthly "
             "charges are correlated with each other and with services; read their bars with care.",
             fontsize=7.5, color=TEXT_2, wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES / "odds_ratios.png", dpi=200)
    plt.close(fig)


def plot_importance(imp):
    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(top["feature"], top["auc_drop_mean"], xerr=top["auc_drop_std"], color=BLUE,
            height=0.6, error_kw={"ecolor": TEXT_2, "elinewidth": 1})
    ax.set_xlabel("Drop in test-set AUC when the feature is shuffled")
    ax.set_title("What the model relies on most (permutation importance, test set)")
    _style(ax, "x")
    fig.tight_layout()
    fig.savefig(FIGURES / "permutation_importance.png", dpi=200)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    train, test = load()

    rates = churn_rates(train)
    model = fit_model(train)
    odds, imp = odds_ratios(model), importance(model, test)

    rates.to_csv(RESULTS / "churn_rate_by_group.csv", index=False)
    odds.to_csv(RESULTS / "odds_ratios.csv", index=False)
    imp.to_csv(RESULTS / "permutation_importance.csv", index=False)

    overall = train["Churn"].eq("Yes").mean()
    plot_rates(rates, overall)
    plot_odds(odds)
    plot_importance(imp)

    print(f"Overall training churn rate: {overall:.3f}")
    print("\nFeatures ranked by churn-rate spread between groups:")
    print(rates.drop_duplicates("feature")[["feature", "feature_spread"]].to_string(index=False))
    print("\nLargest odds ratios (higher risk):")
    print(odds.head(5).to_string(index=False))
    print("\nSmallest odds ratios (lower risk):")
    print(odds.tail(5).to_string(index=False))
    print("\nPermutation importance (test AUC drop):")
    print(imp.head(6).to_string(index=False))
    print(f"\nTables -> {RESULTS.name}/   Charts -> {FIGURES.name}/")


if __name__ == "__main__":
    main()
