# Day 3 — Core concepts

## 1. What a decision tree is
A flowchart of yes/no questions on single features: "median_income ≤ 5.1?" then "INLAND?" and so on. Each question splits the data in two. A leaf at the bottom predicts the average target of the training rows that land there (regression), or the majority class (classification). The result is a piecewise-constant function: a staircase, not a line.

## 2. How a split is chosen (CART)
Try every feature and every threshold between neighbouring sorted values. Pick the split that most reduces impurity:
- **Regression:** sum of squared errors (equivalently variance). Gain = SSE(parent) − SSE(left) − SSE(right).
- **Classification:** Gini impurity 1 − Σp_k², or entropy −Σp_k log p_k (information gain).

The algorithm is greedy: the best split now, with no look-ahead. Sorting plus cumulative sums makes it O(n log n) per feature per node.

## 3. Stopping rules (pre-pruning)
`max_depth`, `min_samples_leaf`, `min_samples_split` and a minimum gain stop the tree from growing until every leaf holds a single row. Post-pruning (cost-complexity pruning, `ccp_alpha`) grows a full tree, then cuts back branches that don't earn their complexity.

## 4. Overfitting and bias-variance
- **Shallow tree:** high bias, so it underfits.
- **Unlimited tree:** zero training error (here 15,822 leaves, training R² = 1.0) but high variance, so it overfits (test R² 0.636).

The sweet spot is found on validation data (depth 10 here), never the test set.

## 5. Why trees don't need scaling
A split compares values of one feature against a threshold. Rescaling a feature moves the threshold but not the split. Trees also handle non-linear relationships and feature interactions automatically.

## 6. Weaknesses of a single tree
- **High variance:** small data changes produce a very different tree.
- **Staircase predictions:** not smooth.
- **No extrapolation:** it can't predict outside the range of the training targets.
- **Greedy splits** can miss the globally best tree.

## 7. Bagging (bootstrap aggregating)
Train many models on bootstrap samples (n rows drawn with replacement) and average their predictions. Averaging B models with variance σ² and pairwise correlation ρ gives variance ρσ² + (1 − ρ)σ²/B. More trees shrink the second term; lower correlation shrinks the first.

## 8. Random forest = bagging + feature subsampling
At each split, a tree only considers a random subset of features (sqrt(d) for classification, about d/3 for regression). This stops every tree from splitting on the same dominant feature (median_income), which lowers the correlation ρ between trees. That's the key reason forests beat plain bagging.

## 9. Out-of-bag (OOB) evaluation
A bootstrap sample leaves out about 1/e ≈ 37% of the rows. Predict each row using only the trees that didn't see it, and you get a validation score for free (OOB R² 0.826 vs test 0.835 here).

## 10. Feature importance
- **Impurity-based (MDI):** total impurity reduction from splits on a feature, averaged over trees. It's fast, but biased toward high-cardinality, continuous features.
- **Permutation importance:** shuffle one feature and measure how much the score drops. Slower but more reliable.

## 11. Hyperparameters that matter
- `n_estimators`: more is never worse for accuracy, just slower; it plateaus.
- `max_features`: controls the diversity of the trees.
- `max_depth` and `min_samples_leaf`: forests usually grow deep trees, because averaging handles the variance.

## 12. Bagging vs boosting (preview)
- **Bagging / random forest:** independent deep trees trained in parallel; mainly reduces variance.
- **Boosting (XGBoost, LightGBM):** shallow trees trained in sequence, each one fixing the previous ones' errors; mainly reduces bias. Boosting usually wins on tabular data, at the cost of more tuning.

## Interview questions to practise
1. How does a decision tree choose a split? Gini vs entropy vs variance reduction?
2. Why does an unlimited-depth tree overfit, and how do you control it?
3. Why don't trees need feature scaling?
4. Explain bagging and why it reduces variance.
5. What makes a random forest different from plain bagging? Why does `max_features` help?
6. What is the out-of-bag score and why is it about 37%?
7. Can a random forest extrapolate? What happens on a rising time trend?
8. Why can impurity-based feature importance mislead, and what's the alternative?
9. Random forest vs gradient boosting: when would you pick each?
10. Does adding more trees to a random forest cause overfitting? (No, but returns diminish.)
