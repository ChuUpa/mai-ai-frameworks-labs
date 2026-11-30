import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from src.models.tree import MyDecisionTreeClassifier, MyDecisionTreeRegressor


def _fit_one(tree_cls, params, X, y, seed, bootstrap):
    rng = np.random.default_rng(seed)
    n = len(X)
    counts = np.bincount(rng.integers(0, n, n), minlength=n) if bootstrap else np.ones(n, dtype=int)
    used = counts > 0
    tree = tree_cls(**params, random_state=int(rng.integers(0, 2 ** 31 - 1)))
    tree.fit(X[used], y[used], sample_weight=counts[used])
    return tree, used


class _BaseForest(BaseEstimator):
    _tree_cls = None
    _default_max_features = None

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features="default", bootstrap=True, oob_score=False, n_jobs=None, random_state=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.n_jobs = n_jobs
        self.random_state = random_state

    def _tree_params(self):
        mf = self._default_max_features if self.max_features == "default" else self.max_features
        return {"max_depth": self.max_depth, "min_samples_split": self.min_samples_split,
                "min_samples_leaf": self.min_samples_leaf, "max_features": mf}

    def _fit_trees(self, X, y):
        seeds = np.random.default_rng(self.random_state).integers(0, 2 ** 31 - 1, self.n_estimators)
        result = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_one)(self._tree_cls, self._tree_params(), X, y, int(s), self.bootstrap)
            for s in seeds)
        self.estimators_ = [tree for tree, _ in result]
        self._bootstrap_idx = [idx for _, idx in result]
        self.feature_importances_ = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        self.n_features_in_ = X.shape[1]

    def _oob_mask(self, n):
        for used in self._bootstrap_idx:
            yield ~used


class MyRandomForestClassifier(ClassifierMixin, _BaseForest):
    _tree_cls = MyDecisionTreeClassifier
    _default_max_features = "sqrt"

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self._fit_trees(X, y)
        if self.oob_score and self.bootstrap:
            proba = np.zeros((len(X), len(self.classes_)))
            for tree, mask in zip(self.estimators_, self._oob_mask(len(X))):
                proba[mask] += self._aligned_proba(tree, X[mask])
            seen = proba.sum(axis=1) > 0
            self.oob_decision_function_ = proba / np.maximum(proba.sum(axis=1, keepdims=True), 1e-12)
            pred = self.classes_[np.argmax(proba, axis=1)]
            self.oob_score_ = float((pred[seen] == y[seen]).mean())
        return self

    def _aligned_proba(self, tree, X):
        p = tree.predict_proba(X)
        if len(tree.classes_) == len(self.classes_):
            return p
        out = np.zeros((len(X), len(self.classes_)))
        out[:, np.searchsorted(self.classes_, tree.classes_)] = p
        return out

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.mean([self._aligned_proba(t, X) for t in self.estimators_], axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class MyRandomForestRegressor(RegressorMixin, _BaseForest):
    _tree_cls = MyDecisionTreeRegressor
    _default_max_features = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self._fit_trees(X, y)
        if self.oob_score and self.bootstrap:
            total, count = np.zeros(len(X)), np.zeros(len(X))
            for tree, mask in zip(self.estimators_, self._oob_mask(len(X))):
                total[mask] += tree.predict(X[mask])
                count[mask] += 1
            seen = count > 0
            self.oob_prediction_ = np.where(seen, total / np.maximum(count, 1), np.nan)
            resid = y[seen] - self.oob_prediction_[seen]
            self.oob_score_ = float(1 - (resid ** 2).sum() / ((y[seen] - y[seen].mean()) ** 2).sum())
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.mean([t.predict(X) for t in self.estimators_], axis=0)
