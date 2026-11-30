import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


def _sigmoid(z):
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


class MyLinearRegression(RegressorMixin, BaseEstimator):
    def __init__(self, alpha=0.0, solver="normal", lr=0.01, n_iter=5000, tol=1e-8):
        self.alpha = alpha
        self.solver = solver
        self.lr = lr
        self.n_iter = n_iter
        self.tol = tol

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean

        if self.solver == "normal":
            A = Xc.T @ Xc + self.alpha * np.eye(d)
            self.coef_ = np.linalg.lstsq(A, Xc.T @ yc, rcond=None)[0]
        elif self.solver == "gd":
            w = np.zeros(d)
            self.loss_history_ = []
            for _ in range(self.n_iter):
                resid = Xc @ w - yc
                grad = (2.0 / n) * (Xc.T @ resid + self.alpha * w)
                w -= self.lr * grad
                self.loss_history_.append(float(resid @ resid / n))
                if np.linalg.norm(grad) < self.tol:
                    break
            self.coef_ = w
        else:
            raise ValueError(f"Неизвестный solver: {self.solver}")

        self.intercept_ = y_mean - x_mean @ self.coef_
        return self

    def predict(self, X):
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_


class MyLogisticRegression(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1.0, class_weight=None, solver="newton", lr=0.5, n_iter=None, tol=1e-8):
        self.C = C
        self.class_weight = class_weight
        self.solver = solver
        self.lr = lr
        self.n_iter = n_iter
        self.tol = tol

    @staticmethod
    def _loss(Xb, y01, s, theta, C, n):
        z = Xb @ theta
        ll = (s * (np.logaddexp(0.0, z) - y01 * z)).mean()
        w = theta[1:]
        return ll + (w @ w) / (2.0 * C * n)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        self.classes_, y01 = np.unique(np.asarray(y), return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("Реализована только бинарная классификация")
        n, d = X.shape
        y01 = y01.astype(np.float64)

        if self.class_weight == "balanced":
            counts = np.bincount(y01.astype(int))
            s = (n / (2.0 * counts))[y01.astype(int)]
        else:
            s = np.ones(n)

        Xb = np.hstack([np.ones((n, 1)), X])
        theta = np.zeros(d + 1)
        reg = np.full(d + 1, 1.0 / (self.C * n))
        reg[0] = 0.0
        max_iter = self.n_iter or (100 if self.solver == "newton" else 5000)

        self.loss_history_ = []
        for it in range(max_iter):
            p = _sigmoid(Xb @ theta)
            grad = Xb.T @ (s * (p - y01)) / n + reg * theta
            self.loss_history_.append(self._loss(Xb, y01, s, theta, self.C, n))
            if np.linalg.norm(grad) < self.tol:
                break
            if self.solver == "newton":
                h = s * p * (1.0 - p) / n
                H = (Xb * h[:, None]).T @ Xb + np.diag(reg)
                step = np.linalg.lstsq(H, grad, rcond=None)[0]
                t, cur = 1.0, self.loss_history_[-1]
                while t > 1e-8 and self._loss(Xb, y01, s, theta - t * step, self.C, n) > cur:
                    t /= 2.0
                theta = theta - t * step
            elif self.solver == "gd":
                theta = theta - self.lr * grad
            else:
                raise ValueError(f"Неизвестный solver: {self.solver}")

        self.n_iter_ = it + 1
        self.intercept_, self.coef_ = theta[0], theta[1:]
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        p1 = _sigmoid(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]
