"""Собственная реализация метода k ближайших соседей (KNN) на numpy.

Классы совместимы с API sklearn (fit / predict / predict_proba, get_params),
поэтому их можно класть в Pipeline и использовать в cross_val_score / GridSearchCV.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class _KNNBase(BaseEstimator):
    """Общая часть: хранение выборки и поиск k ближайших соседей.

    Параметры
    ---------
    n_neighbors : int — число соседей k.
    weights : "uniform" | "distance" — все соседи равны или вес = 1 / расстояние.
    p : int — степень метрики Минковского (1 — манхэттенская, 2 — евклидова).
    batch_size : int — сколько объектов обрабатывать за раз (экономия памяти).
    """

    def __init__(self, n_neighbors=5, weights="uniform", p=2, batch_size=256):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p
        self.batch_size = batch_size

    def fit(self, X, y):
        # KNN — «ленивый» алгоритм: обучение = просто запомнить выборку
        self.X_train_ = np.asarray(X, dtype=np.float64)
        self.y_train_ = np.asarray(y)
        if self.n_neighbors > len(self.X_train_):
            raise ValueError("n_neighbors больше размера обучающей выборки")
        return self

    def _distances(self, batch):
        """Матрица расстояний (размер batch × n_train)."""
        if self.p == 2:
            # ||a - b||² = ||a||² + ||b||² - 2·a·b — быстро через матричное умножение
            sq = ((batch ** 2).sum(1)[:, None] + (self.X_train_ ** 2).sum(1)[None, :]
                  - 2.0 * batch @ self.X_train_.T)
            return np.sqrt(np.maximum(sq, 0.0))  # max убирает отрицательный шум округления
        diff = np.abs(batch[:, None, :] - self.X_train_[None, :, :])
        if self.p == 1:
            return diff.sum(axis=2)
        return (diff ** self.p).sum(axis=2) ** (1.0 / self.p)

    def kneighbors(self, X):
        """Возвращает (расстояния, индексы) k ближайших соседей для каждого объекта X."""
        X = np.asarray(X, dtype=np.float64)
        k = self.n_neighbors
        # для p != 2 создаётся 3D-массив, поэтому батч делаем меньше
        bs = self.batch_size if self.p == 2 else max(1, self.batch_size // 8)
        all_dist, all_idx = [], []
        for start in range(0, len(X), bs):
            d = self._distances(X[start:start + bs])
            # argpartition находит k минимальных за O(n), без полной сортировки
            idx = np.argpartition(d, k - 1, axis=1)[:, :k]
            dist = np.take_along_axis(d, idx, axis=1)
            order = np.argsort(dist, axis=1)  # упорядочиваем только k найденных
            all_idx.append(np.take_along_axis(idx, order, axis=1))
            all_dist.append(np.take_along_axis(dist, order, axis=1))
        return np.vstack(all_dist), np.vstack(all_idx)

    def _neighbor_weights(self, dist):
        if self.weights == "uniform":
            return np.ones_like(dist)
        if self.weights == "distance":
            with np.errstate(divide="ignore"):
                w = 1.0 / dist
            # Если есть сосед на нулевом расстоянии — голосуют только такие соседи
            zero = dist == 0
            rows = zero.any(axis=1)
            w[rows] = zero[rows].astype(float)
            return w
        raise ValueError(f"Неизвестный тип весов: {self.weights}")


class MyKNNClassifier(ClassifierMixin, _KNNBase):
    """KNN-классификатор: класс определяется взвешенным голосованием соседей."""

    def fit(self, X, y):
        super().fit(X, y)
        # переводим метки в индексы 0..C-1, чтобы удобно считать голоса
        self.classes_, self.y_encoded_ = np.unique(self.y_train_, return_inverse=True)
        return self

    def predict_proba(self, X):
        dist, idx = self.kneighbors(X)
        w = self._neighbor_weights(dist)
        labels = self.y_encoded_[idx]
        proba = np.zeros((len(idx), len(self.classes_)))
        for c in range(len(self.classes_)):
            proba[:, c] = (w * (labels == c)).sum(axis=1)  # сумма весов голосов за класс c
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class MyKNNRegressor(RegressorMixin, _KNNBase):
    """KNN-регрессор: прогноз = взвешенное среднее целевой переменной соседей."""

    def predict(self, X):
        dist, idx = self.kneighbors(X)
        w = self._neighbor_weights(dist)
        y_nb = self.y_train_[idx].astype(np.float64)
        return (w * y_nb).sum(axis=1) / w.sum(axis=1)
