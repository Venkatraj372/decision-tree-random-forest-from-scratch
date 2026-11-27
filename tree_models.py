"""
Decision tree and random forest regressors, from scratch in NumPy.

Decision tree (CART for regression):
  At each node, try every feature and every split point, and pick the one
  that most reduces the sum of squared errors (SSE). Recurse until a stopping
  rule (max depth / min samples per leaf) is hit. A leaf predicts the mean.

Random forest:
  Train many deep trees, each on a bootstrap sample of the rows and with a
  random subset of features considered at every split. Average them.
  Individual trees overfit in different ways, so averaging cancels much of
  the noise (lower variance) while keeping their flexibility (low bias).
"""
import numpy as np


class DecisionTreeRegressorScratch:
    def __init__(self, max_depth=None, min_samples_leaf=1, max_features=None, random_state=None):
        """
        max_features: None (all features), an int, or a float fraction, used
                      by random forests to decorrelate trees.
        """
        self.max_depth = max_depth if max_depth is not None else np.inf
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = np.random.default_rng(random_state)

    # ---------- training ----------
    def fit(self, X, y):
        self.n_features_ = X.shape[1]
        # Flat arrays describe the tree: node i splits on feature[i] at threshold[i];
        # leaves have feature -1 and store a prediction in value[i].
        self.feature, self.threshold, self.left, self.right, self.value = [], [], [], [], []
        self.feature_importances_ = np.zeros(self.n_features_)
        self._build(X, y, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        self.feature = np.array(self.feature)
        self.threshold = np.array(self.threshold)
        self.left = np.array(self.left)
        self.right = np.array(self.right)
        self.value = np.array(self.value)
        return self

    def _n_candidate_features(self):
        mf = self.max_features
        if mf is None:
            return self.n_features_
        if isinstance(mf, float):
            return max(1, int(round(mf * self.n_features_)))
        return min(mf, self.n_features_)

    def _best_split(self, X, y):
        """Return (feature, threshold, sse_reduction) of the best split, or None.

        For each feature: sort the rows, then use cumulative sums so the SSE of
        every possible left/right split is computed in one vectorised pass:
            SSE = sum(y²) − (sum y)² / n
        """
        n = len(y)
        msl = self.min_samples_leaf
        parent_sse = np.sum(y ** 2) - y.sum() ** 2 / n
        best = None
        best_gain = 1e-12

        features = self.rng.choice(self.n_features_, self._n_candidate_features(), replace=False)
        for f in features:
            order = np.argsort(X[:, f], kind="mergesort")
            xs, ys = X[order, f], y[order]

            csum = np.cumsum(ys)
            csq = np.cumsum(ys ** 2)
            n_left = np.arange(1, n)                     # split after position i -> i+1 rows on the left
            sum_l, sq_l = csum[:-1], csq[:-1]
            sum_r, sq_r = csum[-1] - sum_l, csq[-1] - sq_l
            n_right = n - n_left

            sse = (sq_l - sum_l ** 2 / n_left) + (sq_r - sum_r ** 2 / n_right)

            # invalid: equal neighbouring values (can't split between them) or leaves too small
            valid = (xs[1:] != xs[:-1]) & (n_left >= msl) & (n_right >= msl)
            if not valid.any():
                continue
            sse = np.where(valid, sse, np.inf)
            i = int(np.argmin(sse))
            gain = parent_sse - sse[i]
            if gain > best_gain:
                best_gain = gain
                best = (int(f), (xs[i] + xs[i + 1]) / 2, gain)
        return best

    def _new_node(self, value):
        self.feature.append(-1)
        self.threshold.append(0.0)
        self.left.append(-1)
        self.right.append(-1)
        self.value.append(value)
        return len(self.value) - 1

    def _build(self, X, y, depth):
        node = self._new_node(float(y.mean()))
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or np.all(y == y[0]):
            return node

        split = self._best_split(X, y)
        if split is None:
            return node

        f, t, gain = split
        self.feature_importances_[f] += gain   # importance = total SSE reduction by this feature
        mask = X[:, f] <= t
        self.feature[node], self.threshold[node] = f, t
        self.left[node] = self._build(X[mask], y[mask], depth + 1)
        self.right[node] = self._build(X[~mask], y[~mask], depth + 1)
        return node

    # ---------- prediction ----------
    def predict(self, X):
        """Route all rows down the tree together, level by level (vectorised)."""
        node = np.zeros(len(X), dtype=int)
        active = self.feature[node] != -1
        while active.any():
            idx = np.where(active)[0]
            n = node[idx]
            go_left = X[idx, self.feature[n]] <= self.threshold[n]
            node[idx] = np.where(go_left, self.left[n], self.right[n])
            active = self.feature[node] != -1
        return self.value[node]

    @property
    def n_leaves(self):
        return int(np.sum(self.feature == -1))

    @property
    def depth(self):
        depths = np.zeros(len(self.feature), dtype=int)
        for i in range(len(self.feature)):          # children always come after parents
            if self.feature[i] != -1:
                depths[self.left[i]] = depths[self.right[i]] = depths[i] + 1
        return int(depths.max())


class RandomForestRegressorScratch:
    def __init__(self, n_estimators=50, max_depth=None, min_samples_leaf=1,
                 max_features=1 / 3, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        n = len(y)
        self.trees_ = []
        oob_sum = np.zeros(n)
        oob_count = np.zeros(n)

        for _ in range(self.n_estimators):
            # Bootstrap: sample n rows WITH replacement (~63% unique rows per tree)
            idx = rng.integers(0, n, n)
            tree = DecisionTreeRegressorScratch(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(rng.integers(1 << 31)),
            ).fit(X[idx], y[idx])
            self.trees_.append(tree)

            # Out-of-bag rows (~37%) were never seen by this tree: a free validation set
            oob = np.ones(n, dtype=bool)
            oob[idx] = False
            oob_sum[oob] += tree.predict(X[oob])
            oob_count[oob] += 1

        seen = oob_count > 0
        oob_pred = oob_sum[seen] / oob_count[seen]
        y_seen = y[seen]
        self.oob_r2_ = 1 - np.sum((y_seen - oob_pred) ** 2) / np.sum((y_seen - y_seen.mean()) ** 2)
        self.feature_importances_ = np.mean([t.feature_importances_ for t in self.trees_], axis=0)
        return self

    def predict(self, X):
        return np.mean([t.predict(X) for t in self.trees_], axis=0)

    def staged_predict(self, X):
        """Prediction after 1, 2, ..., n trees, to see how accuracy grows with the forest."""
        running = np.zeros(len(X))
        for k, tree in enumerate(self.trees_, start=1):
            running += tree.predict(X)
            yield running / k
