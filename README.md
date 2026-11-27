# Day 3 / 30 — Decision Trees vs Random Forests from Scratch

A decision tree and a random forest built from scratch in NumPy, tested on the **same California housing data and the same train/test split as [Day 1's linear regression](https://github.com/Venkatraj372/linear-regression-from-scratch)**. Day 1 ended with "a straight line can't capture this." This project shows what can.

Part of my **30 Days of AI** series. Day 2: [logistic regression and why accuracy lies](https://github.com/Venkatraj372/logistic-regression-from-scratch).

## Results (test set, 4,128 districts)

| Model | RMSE | Test R² | Train R² |
|---|---|---|---|
| Day 1: linear regression | $71,254 | 0.623 | — |
| Scratch tree, unlimited depth | $69,997 | 0.636 | **1.000** |
| Scratch tree, depth 10 | $58,637 | 0.745 | 0.828 |
| scikit-learn tree, depth 10 | $58,718 | 0.744 | — |
| **Scratch random forest, 100 trees** | **$47,140** | **0.835** | — |
| scikit-learn random forest, 100 trees | $47,126 | 0.835 | — |

- **Error drops by a third:** the random forest cuts RMSE from $71k to $47k compared with linear regression, and explains 83.5% of price variance instead of 62%.
- **The unlimited tree memorised the training set.** It grew 15,822 leaves, 37 levels deep, and hit a perfect training R² of 1.000, yet scored only 0.636 on test data. That's classic overfitting.
- **Depth 10 was chosen on a validation split carved from the training data,** not by peeking at the test set.
- **Matches scikit-learn:** the scratch forest's test R² is the same as sklearn's (0.835). Its out-of-bag R² is 0.826, versus 0.826 for sklearn. With continuous features (no tied splits), the scratch tree's predictions are identical to sklearn's (see the tests).
- **Speed:** sklearn trains the forest in 1.6 s with optimised C code across all cores, versus 113 s for the pure-NumPy version.

![Linear vs forest](plots/linear_vs_forest.png)

## One tree overfits; many trees don't

![Depth vs overfitting](plots/depth_overfitting.png)

As depth grows, training R² climbs to 1.0 while test R² peaks around depth 9–10 and then falls. That's the bias-variance trade-off in one picture.

![Forest size](plots/forest_size.png)

A single deep tree inside the forest scores just **0.60**, worse than linear regression. Averaging trees reaches 0.79 with 5 trees, 0.81 with 10 and 0.835 with 100. Each tree overfits differently, and averaging cancels out their individual errors.

## What the forest relies on

![Feature importance](plots/feature_importance.png)

Median income is the biggest driver (33% of total error reduction), then being inland (15%) and crowding (people per household, 12%). Trees pick up non-linear effects and interactions, like location × income, that a straight line can't.

## What I learned

1. **A single tree is easy to overfit.** With no depth limit it memorises the data. `max_depth` and `min_samples_leaf` are the brakes, and you tune them on validation data.
2. **Random forests = bagging + feature randomness.** Each tree sees a bootstrap sample of the rows and a random third of the features at each split. That decorrelates the trees, so averaging them actually reduces variance.
3. **Out-of-bag (OOB) score is a free validation set.** Each tree never sees about 37% of the rows, so the forest can score itself without a holdout. OOB R² of 0.826 closely tracks the test R² of 0.835.
4. **Trees don't need feature scaling.** Splits only compare values within a single feature.
5. **Trees can't extrapolate.** A leaf predicts the average of its training rows, so the forest never predicts above $500k. That happens to suit this capped data, but would fail on a rising trend.
6. **More trees never overfit, but returns flatten.** Going from 50 to 100 trees added only 0.003 R².

## How it works

**Finding the best split.** At each node, for every candidate feature, sort the values and use cumulative sums to compute the squared error of every possible left/right split in one vectorised pass:

```
SSE(node) = Σy² − (Σy)² / n
gain      = SSE(parent) − [SSE(left) + SSE(right)]
```

The split with the largest gain wins. Recurse on each side until a stopping rule is hit; a leaf predicts the mean of its rows.

**Random forest:**

```
for each of 100 trees:
    rows     = bootstrap sample (n rows drawn with replacement)
    at each split, consider a random 1/3 of the features
prediction = average of all trees
```

Feature importance is the total SSE reduction each feature produced, averaged across trees and normalised to sum to 1.

## Run it

```bash
pip install -r requirements.txt
python train.py   # about 2 minutes (100 trees in pure NumPy); downloads data on the first run
pytest -q         # 5 tests: matches sklearn, respects limits, memorises when unlimited, forest beats tree, importances
```

## Files

- `tree_models.py`: `DecisionTreeRegressorScratch` and `RandomForestRegressorScratch` (bootstrap, feature subsampling, OOB score, feature importance)
- `train.py`: depth sweep, model comparison with Day 1 and sklearn, plots
- `test_tree_models.py`: unit tests
- `CONCEPTS.md`: study notes and interview questions

Dataset: 1990 California census housing data, via [Aurélien Géron's handson-ml2 repo](https://github.com/ageron/handson-ml2).
