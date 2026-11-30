import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from src.models.tree import MyDecisionTreeRegressor


def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class _BaseBoosting(BaseEstimator):
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=1,
                 subsample=1.0, max_features=None, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.max_features = max_features
        self.random_state = random_state

    def _boost(self, X, y):
        n = len(X)
        rng = np.random.default_rng(self.random_state)
        F = np.full(n, self.init_, dtype=np.float64)
        self.estimators_ = []
        self.train_score_ = []
        n_sub = max(1, int(round(self.subsample * n)))
        for _ in range(self.n_estimators):
            idx = np.sort(rng.choice(n, n_sub, replace=False)) if n_sub < n else np.arange(n)
            residual = self._negative_gradient(y[idx], F[idx])
            tree = MyDecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                                           max_features=self.max_features,
                                           random_state=int(rng.integers(0, 2 ** 31 - 1)))
            tree.fit(X[idx], residual)
            self._update_leaves(tree, X[idx], y[idx], F[idx], residual)
            F += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
            self.train_score_.append(self._loss(y, F))
        self.train_score_ = np.array(self.train_score_)
        imp = np.sum([t.feature_importances_ for t in self.estimators_], axis=0)
        self.feature_importances_ = imp / imp.sum() if imp.sum() > 0 else imp
        self.n_features_in_ = X.shape[1]
        return self

    def _update_leaves(self, tree, X, y, F, residual):
        pass

    def _raw_predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        F = np.full(len(X), self.init_, dtype=np.float64)
        for tree in self.estimators_:
            F += self.learning_rate * tree.predict(X)
        return F

    def _staged_raw_predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        F = np.full(len(X), self.init_, dtype=np.float64)
        for tree in self.estimators_:
            F = F + self.learning_rate * tree.predict(X)
            yield F


class MyGradientBoostingRegressor(RegressorMixin, _BaseBoosting):
    @staticmethod
    def _negative_gradient(y, F):
        return y - F

    @staticmethod
    def _loss(y, F):
        return float(np.mean((y - F) ** 2))

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.init_ = float(y.mean())
        return self._boost(X, y)

    def predict(self, X):
        return self._raw_predict(X)

    def staged_predict(self, X):
        yield from self._staged_raw_predict(X)


class MyGradientBoostingClassifier(ClassifierMixin, _BaseBoosting):
    @staticmethod
    def _negative_gradient(y, F):
        return y - _sigmoid(F)

    @staticmethod
    def _loss(y, F):
        return float(np.mean(np.logaddexp(0.0, F) - y * F))

    def _update_leaves(self, tree, X, y, F, residual):
        leaves = tree.apply(X)
        p = _sigmoid(F)
        num = np.bincount(leaves, weights=residual, minlength=len(tree.value_))
        den = np.bincount(leaves, weights=p * (1.0 - p), minlength=len(tree.value_))
        is_leaf = tree.feature_ < 0
        gamma = np.where(den > 1e-150, num / np.maximum(den, 1e-150), 0.0)
        tree.value_[is_leaf, 0] = gamma[is_leaf]

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.classes_, y01 = np.unique(np.asarray(y), return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("Реализована только бинарная классификация")
        y01 = y01.astype(np.float64)
        prior = np.clip(y01.mean(), 1e-12, 1 - 1e-12)
        self.init_ = float(np.log(prior / (1 - prior)))
        return self._boost(X, y01)

    def decision_function(self, X):
        return self._raw_predict(X)

    def predict_proba(self, X):
        p1 = _sigmoid(self._raw_predict(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[(self._raw_predict(X) > 0).astype(int)]

    def staged_predict_proba(self, X):
        for F in self._staged_raw_predict(X):
            p1 = _sigmoid(F)
            yield np.column_stack([1 - p1, p1])
