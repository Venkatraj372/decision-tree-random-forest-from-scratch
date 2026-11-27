"""Run: pytest -q"""
import numpy as np
from sklearn.tree import DecisionTreeRegressor

from tree_models import DecisionTreeRegressorScratch, RandomForestRegressorScratch


def make_data(seed=0, n=3000, noise=0.3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = 3 * np.sin(X[:, 0]) + X[:, 1] ** 2 + rng.normal(scale=noise, size=n)
    return X, y


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def test_tree_matches_sklearn_on_continuous_features():
    # with continuous features there are no tied splits, so both trees must be identical
    X, y = make_data()
    ours = DecisionTreeRegressorScratch(max_depth=8, min_samples_leaf=3).fit(X, y)
    sk = DecisionTreeRegressor(max_depth=8, min_samples_leaf=3).fit(X, y)
    assert np.allclose(ours.predict(X), sk.predict(X))


def test_depth_and_leaf_limits_are_respected():
    X, y = make_data()
    tree = DecisionTreeRegressorScratch(max_depth=4, min_samples_leaf=50).fit(X, y)
    assert tree.depth <= 4
    assert tree.n_leaves <= 2 ** 4
    leaf_of_row = [tree.predict(X[i:i + 1])[0] for i in range(len(X))]
    _, counts = np.unique(leaf_of_row, return_counts=True)
    assert counts.min() >= 50


def test_unlimited_tree_memorises_training_data():
    X, y = make_data(n=500)
    tree = DecisionTreeRegressorScratch().fit(X, y)
    assert np.isclose(r2(y, tree.predict(X)), 1.0)


def test_forest_generalises_better_than_one_deep_tree():
    # noisy data: a single deep tree memorises the noise, averaging cancels it
    X, y = make_data(seed=1, noise=1.5)
    X_test, y_test = make_data(seed=2, n=1000, noise=1.5)
    tree = DecisionTreeRegressorScratch().fit(X, y)
    forest = RandomForestRegressorScratch(n_estimators=30, max_features=None, random_state=0).fit(X, y)
    assert r2(y_test, forest.predict(X_test)) > r2(y_test, tree.predict(X_test)) + 0.05
    assert 0.5 < forest.oob_r2_ < 1.0


def test_feature_importance_finds_the_informative_features():
    X, y = make_data()
    imp = DecisionTreeRegressorScratch(max_depth=6).fit(X, y).feature_importances_
    assert np.isclose(imp.sum(), 1.0)
    assert set(np.argsort(-imp)[:2]) == {0, 1}   # only features 0 and 1 drive y
