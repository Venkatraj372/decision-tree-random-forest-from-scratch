"""
Day 3 of 30 Days of AI: decision trees vs random forests, from scratch,
on the same California housing data as Day 1's linear regression.

Run:  python train.py   (about 2 minutes: the forest trains 100 trees in pure NumPy)
Outputs: printed metrics, results.json, plots/
"""
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from tree_models import DecisionTreeRegressorScratch, RandomForestRegressorScratch

DATA_URL = (
    "https://raw.githubusercontent.com/ageron/handson-ml2/"
    "master/datasets/housing/housing.csv"
)
SEED = 42
N_TREES = 100


def load_data():
    path = "housing.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    df = pd.read_csv(DATA_URL)
    df.to_csv(path, index=False)
    return df


def prepare_features(df):
    """Identical to Day 1, so the comparison with linear regression is fair."""
    df = df.copy()
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    df["bedrooms_per_room"] = df["bedrooms_per_room"].fillna(df["bedrooms_per_room"].median())
    df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True, dtype=float)
    y = df["median_house_value"].to_numpy() / 100_000
    X = df.drop(columns=["median_house_value", "total_rooms", "total_bedrooms", "population", "households"])
    return X, y


def split(X, y, seed=SEED):
    """Same split as Day 1 -> 16,512 train / 4,128 test."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    cut = int(len(X) * 0.8)
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def rmse_usd(y, p):
    return round(float(np.sqrt(np.mean((y - p) ** 2))) * 100_000)


def linear_regression_predict(X_train, y_train, X_test):
    """Day 1's model (normal equation on standardised features) as the baseline."""
    mean, std = X_train.mean(0), X_train.std(0)
    std[std == 0] = 1
    A = np.c_[np.ones(len(X_train)), (X_train - mean) / std]
    theta, *_ = np.linalg.lstsq(A, y_train, rcond=None)
    return np.c_[np.ones(len(X_test)), (X_test - mean) / std] @ theta


def main():
    os.makedirs("plots", exist_ok=True)
    X_df, y = prepare_features(load_data())
    names = list(X_df.columns)
    X = X_df.to_numpy(dtype=float)
    X_train, X_test, y_train, y_test = split(X, y)
    print(f"Data: {len(y):,} districts, {X.shape[1]} features (no scaling needed for trees)\n")

    # ---- 1. How deep should a single tree be? (bias-variance in one picture) ----
    depths = list(range(1, 21))
    train_r2, test_r2 = [], []
    for d in depths:
        t = DecisionTreeRegressorScratch(max_depth=d, min_samples_leaf=1, random_state=SEED).fit(X_train, y_train)
        train_r2.append(r2(y_train, t.predict(X_train)))
        test_r2.append(r2(y_test, t.predict(X_test)))
    # choose depth with a holdout carved from TRAIN data, never the test set
    Xa, Xv, ya, yv = split(X_train, y_train, seed=7)
    val_r2 = [r2(yv, DecisionTreeRegressorScratch(max_depth=d, min_samples_leaf=5, random_state=SEED).fit(Xa, ya).predict(Xv))
              for d in depths]
    best_depth = depths[int(np.argmax(val_r2))]

    # ---- 2. Models ----
    results = []

    def record(name, pred, seconds=None, extra=None):
        row = {"model": name, "rmse_usd": rmse_usd(y_test, pred), "r2": round(r2(y_test, pred), 4)}
        if seconds is not None:
            row["train_seconds"] = round(seconds, 1)
        row.update(extra or {})
        results.append(row)
        return pred

    record("Day 1: linear regression", linear_regression_predict(X_train, y_train, X_test))

    t0 = time.time()
    deep = DecisionTreeRegressorScratch(min_samples_leaf=1, random_state=SEED).fit(X_train, y_train)
    record("Scratch tree, unlimited depth", deep.predict(X_test), time.time() - t0,
           {"train_r2": round(r2(y_train, deep.predict(X_train)), 4), "leaves": deep.n_leaves, "depth": deep.depth})

    t0 = time.time()
    tuned = DecisionTreeRegressorScratch(max_depth=best_depth, min_samples_leaf=5, random_state=SEED).fit(X_train, y_train)
    record(f"Scratch tree, depth {best_depth}", tuned.predict(X_test), time.time() - t0,
           {"train_r2": round(r2(y_train, tuned.predict(X_train)), 4), "leaves": tuned.n_leaves})

    sk_tree = DecisionTreeRegressor(max_depth=best_depth, min_samples_leaf=5, random_state=SEED).fit(X_train, y_train)
    record(f"scikit-learn tree, depth {best_depth}", sk_tree.predict(X_test))

    t0 = time.time()
    forest = RandomForestRegressorScratch(n_estimators=N_TREES, min_samples_leaf=1, max_features=1 / 3,
                                          random_state=SEED).fit(X_train, y_train)
    forest_seconds = time.time() - t0
    forest_pred = record(f"Scratch random forest, {N_TREES} trees", forest.predict(X_test), forest_seconds,
                         {"oob_r2": round(float(forest.oob_r2_), 4)})

    t0 = time.time()
    sk_forest = RandomForestRegressor(n_estimators=N_TREES, max_features=1 / 3, random_state=SEED,
                                      n_jobs=-1, oob_score=True).fit(X_train, y_train)
    record(f"scikit-learn random forest, {N_TREES} trees", sk_forest.predict(X_test), time.time() - t0,
           {"oob_r2": round(float(sk_forest.oob_score_), 4)})

    print(f"{'Model':<40}{'RMSE ($)':>11}{'Test R²':>9}{'Train R²':>10}")
    print("-" * 70)
    for r in results:
        print(f"{r['model']:<40}{r['rmse_usd']:>11,}{r['r2']:>9.3f}{r.get('train_r2', float('nan')):>10.3f}")
    print(f"\nBest single-tree depth (chosen on a validation split): {best_depth}")
    print(f"Unlimited tree: {deep.n_leaves:,} leaves, depth {deep.depth} -> memorised the training set")
    print(f"Forest out-of-bag R²: {forest.oob_r2_:.3f} (estimated without touching the test set)")

    order = np.argsort(-forest.feature_importances_)
    print("\nForest feature importance:")
    for i in order[:6]:
        print(f"  {names[i]:<28}{forest.feature_importances_[i]:.3f}")

    staged = [r2(y_test, p) for p in forest.staged_predict(X_test)]

    # ---------------- Plots ----------------
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(depths, train_r2, "o-", ms=3, label="Train R²")
    ax.plot(depths, test_r2, "o-", ms=3, label="Test R²")
    ax.axvline(best_depth, color="red", ls="--", lw=1, label=f"Chosen depth {best_depth}")
    ax.axhline(results[0]["r2"], color="grey", ls=":", lw=1, label="Day 1 linear regression")
    ax.set_xlabel("Max tree depth")
    ax.set_ylabel("R²")
    ax.set_title("A single tree: deeper fits training data, then overfits")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("plots/depth_overfitting.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(range(1, N_TREES + 1), staged, label="Random forest (test R²)")
    ax.axhline(r2(y_test, tuned.predict(X_test)), color="orange", ls="--", label=f"Best single tree (depth {best_depth})")
    ax.axhline(results[0]["r2"], color="grey", ls=":", label="Day 1 linear regression")
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Test R²")
    ax.set_title("Averaging more trees: big gains early, then a plateau")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig("plots/forest_size.png", dpi=150)
    plt.close(fig)

    top = order[:8][::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.barh([names[i] for i in top], forest.feature_importances_[top])
    ax.set_xlabel("Share of total error reduction")
    ax.set_title("What the forest relies on")
    fig.tight_layout()
    fig.savefig("plots/feature_importance.png", dpi=150)
    plt.close(fig)

    lin_pred = linear_regression_predict(X_train, y_train, X_test)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    for ax, (title, pred) in zip(axes, [("Day 1: linear regression", lin_pred), ("Day 3: random forest", forest_pred)]):
        ax.scatter(y_test * 100, pred * 100, s=4, alpha=0.3)
        ax.plot([0, 550], [0, 550], "r--", lw=1)
        ax.set_xlim(0, 550)
        ax.set_ylim(-100, 650)
        ax.set_title(f"{title}\nR² = {r2(y_test, pred):.2f}")
        ax.set_xlabel("Actual price ($k)")
    axes[0].set_ylabel("Predicted price ($k)")
    fig.tight_layout()
    fig.savefig("plots/linear_vs_forest.png", dpi=150)
    plt.close(fig)

    with open("results.json", "w") as f:
        json.dump({
            "results": results,
            "best_depth": best_depth,
            "forest_oob_r2": round(float(forest.oob_r2_), 4),
            "forest_r2_after_n_trees": {n: round(staged[n - 1], 4) for n in (1, 5, 10, 25, 50, 100)},
            "feature_importance": {names[i]: round(float(forest.feature_importances_[i]), 4) for i in order},
        }, f, indent=2)
    print("\nSaved results.json and plots/")


if __name__ == "__main__":
    main()
