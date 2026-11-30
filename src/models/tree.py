import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class _BaseDecisionTree(BaseEstimator):
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def _n_try(self, d):
        mf = self.max_features
        if mf is None:
            return d
        if mf == "sqrt":
            return max(1, int(np.sqrt(d)))
        if mf == "log2":
            return max(1, int(np.log2(d)))
        if isinstance(mf, float):
            return max(1, int(mf * d))
        return max(1, min(d, int(mf)))

    def _choose_features(self, X_node, d, k, rng):
        if k >= d:
            return np.arange(d)
        non_constant = X_node.max(axis=0) > X_node.min(axis=0)
        perm = rng.permutation(d)
        drawn = perm[:k][non_constant[perm[:k]]]
        if drawn.size == 0:
            rest = perm[k:][non_constant[perm[k:]]]
            drawn = rest[:1]
        return np.sort(drawn)

    def _build(self, X, Y, w):
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        k = self._n_try(d)
        msl = self.min_samples_leaf
        min_split = max(self.min_samples_split, 2 * msl)
        feature, threshold, left, right, value, n_samples = [], [], [], [], [], []
        importances = np.zeros(d)

        def add_node(idx):
            feature.append(-1)
            threshold.append(0.0)
            left.append(-1)
            right.append(-1)
            value.append(self._leaf_value(Y[idx], w[idx]))
            n_samples.append(len(idx))
            return len(feature) - 1

        root_idx = np.arange(n)
        stack = [(add_node(root_idx), root_idx, 0)]
        while stack:
            node, idx, depth = stack.pop()
            m = len(idx)
            if m < min_split or (self.max_depth is not None and depth >= self.max_depth):
                continue
            Ys, ws = Y[idx], w[idx]
            parent = self._node_cost(Ys, ws)
            if parent <= 1e-12:
                continue
            feats = self._choose_features(X[idx], d, k, rng)
            if feats.size == 0:
                continue
            Xn = X[np.ix_(idx, feats)]
            order = np.argsort(Xn, axis=0, kind="stable")
            xs = np.take_along_axis(Xn, order, axis=0)
            valid = xs[:-1] < xs[1:]
            valid[:msl - 1] = False
            valid[m - msl:] = False
            if not valid.any():
                continue
            cost = np.where(valid, self._split_costs(Ys[order], ws[order]), np.inf)
            flat = int(np.argmin(cost.T))
            f_pos, i = divmod(flat, m - 1)
            best_cost = cost[i, f_pos]
            if not np.isfinite(best_cost) or parent - best_cost <= 1e-12:
                continue
            best_j = int(feats[f_pos])
            best_thr = (xs[i, f_pos] + xs[i + 1, f_pos]) / 2.0
            if best_thr >= xs[i + 1, f_pos]:
                best_thr = xs[i, f_pos]
            mask = X[idx, best_j] <= best_thr
            li, ri = idx[mask], idx[~mask]
            importances[best_j] += parent - best_cost
            feature[node], threshold[node] = best_j, best_thr
            left[node], right[node] = add_node(li), add_node(ri)
            stack.append((right[node], ri, depth + 1))
            stack.append((left[node], li, depth + 1))

        self.feature_ = np.array(feature)
        self.threshold_ = np.array(threshold)
        self.left_ = np.array(left)
        self.right_ = np.array(right)
        self.value_ = np.array(value, dtype=np.float64)
        self.n_node_samples_ = np.array(n_samples)
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        self.n_features_in_ = d
        return self

    @staticmethod
    def _weights(sample_weight, n):
        if sample_weight is None:
            return np.ones(n)
        return np.asarray(sample_weight, dtype=np.float64)

    def apply(self, X):
        X = np.asarray(X, dtype=np.float64)
        node = np.zeros(len(X), dtype=np.int64)
        while True:
            f = self.feature_[node]
            active = np.flatnonzero(f >= 0)
            if active.size == 0:
                return node
            cur = node[active]
            go_left = X[active, f[active]] <= self.threshold_[cur]
            node[active] = np.where(go_left, self.left_[cur], self.right_[cur])

    def get_n_leaves(self):
        return int((self.feature_ < 0).sum())

    def get_depth(self):
        depth = np.zeros(len(self.feature_), dtype=int)
        for node in range(len(self.feature_)):
            if self.feature_[node] >= 0:
                depth[self.left_[node]] = depth[self.right_[node]] = depth[node] + 1
        return int(depth.max())


class MyDecisionTreeClassifier(ClassifierMixin, _BaseDecisionTree):
    @staticmethod
    def _leaf_value(Ys, ws):
        counts = (Ys * ws[:, None]).sum(axis=0)
        return counts / counts.sum()

    @staticmethod
    def _node_cost(Ys, ws):
        counts = (Ys * ws[:, None]).sum(axis=0)
        total = ws.sum()
        return total - (counts ** 2).sum() / total

    @staticmethod
    def _split_costs(Ys_sorted, ws_sorted):
        Yw = Ys_sorted * ws_sorted[:, :, None]
        cum = np.cumsum(Yw, axis=0)[:-1]
        right = Yw.sum(axis=0)[None, :, :] - cum
        w_left = np.cumsum(ws_sorted, axis=0)[:-1]
        w_right = ws_sorted.sum(axis=0)[None, :] - w_left
        gini_left = w_left - (cum ** 2).sum(axis=2) / w_left
        gini_right = w_right - (right ** 2).sum(axis=2) / w_right
        return gini_left + gini_right

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        Y = np.eye(len(self.classes_))[y_idx]
        return self._build(X, Y, self._weights(sample_weight, len(X)))

    def predict_proba(self, X):
        return self.value_[self.apply(X)]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class MyDecisionTreeRegressor(RegressorMixin, _BaseDecisionTree):
    @staticmethod
    def _leaf_value(Ys, ws):
        return np.array([np.average(Ys[:, 0], weights=ws)])

    @staticmethod
    def _node_cost(Ys, ws):
        y = Ys[:, 0]
        mu = np.average(y, weights=ws)
        return float((ws * (y - mu) ** 2).sum())

    @staticmethod
    def _split_costs(Ys_sorted, ws_sorted):
        y = Ys_sorted[:, :, 0]
        w_total = ws_sorted.sum(axis=0)
        y = y - (ws_sorted * y).sum(axis=0) / w_total
        wy = ws_sorted * y
        cs = np.cumsum(wy, axis=0)[:-1]
        cs2 = np.cumsum(wy * y, axis=0)[:-1]
        tot, tot2 = wy.sum(axis=0), (wy * y).sum(axis=0)
        w_left = np.cumsum(ws_sorted, axis=0)[:-1]
        w_right = w_total[None, :] - w_left
        sse_left = cs2 - cs ** 2 / w_left
        sse_right = (tot2 - cs2) - (tot - cs) ** 2 / w_right
        return sse_left + sse_right

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        return self._build(X, Y, self._weights(sample_weight, len(X)))

    def predict(self, X):
        return self.value_[self.apply(X), 0]
