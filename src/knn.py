"""K ближайших соседей: классификация и регрессия (своя реализация на numpy).

Евклидово расстояние, полный перебор блоками через матричное умножение
(||q||² − 2·q·t + ||t||²), argpartition для k ближайших. Веса — "uniform" или
"distance" (1/d, при нулевом расстоянии учитываются только совпавшие точки,
как в sklearn).

kneighbors(X, k) отдаёт индексы и расстояния соседей; их можно посчитать один
раз для максимального k и затем получить прогнозы для любого k ≤ max
(predict_from_neighbors) — так перебор k на валидации стоит одного прохода.
"""

import numpy as np


class _KNNBase:
    def __init__(self, k=5, weights="uniform", chunk=512):
        assert weights in ("uniform", "distance")
        self.k = k
        self.weights = weights
        self.chunk = chunk

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=np.float64)
        self.y_ = np.asarray(y)
        self._sq = (self.X_ ** 2).sum(axis=1)
        return self

    def kneighbors(self, Xq, k=None):
        """(idx, dist) формы (n_query, k), соседи отсортированы по расстоянию."""
        k = k or self.k
        Xq = np.asarray(Xq, dtype=np.float64)
        all_idx, all_dist = [], []
        for start in range(0, len(Xq), self.chunk):
            q = Xq[start:start + self.chunk]
            d2 = self._sq[None, :] - 2.0 * (q @ self.X_.T) + (q ** 2).sum(axis=1)[:, None]
            np.maximum(d2, 0.0, out=d2)
            idx = np.argpartition(d2, k - 1, axis=1)[:, :k]
            dk = np.take_along_axis(d2, idx, axis=1)
            order = np.argsort(dk, axis=1, kind="stable")
            all_idx.append(np.take_along_axis(idx, order, axis=1))
            all_dist.append(np.sqrt(np.take_along_axis(dk, order, axis=1)))
        return np.vstack(all_idx), np.vstack(all_dist)

    def _weights(self, dist, weights):
        if weights == "uniform":
            return np.ones_like(dist)
        with np.errstate(divide="ignore"):
            w = 1.0 / dist
        zero = dist == 0
        row_zero = zero.any(axis=1)
        if row_zero.any():
            w[row_zero] = zero[row_zero].astype(float)
        return w

    def predict(self, X):
        idx, dist = self.kneighbors(X)
        return self.predict_from_neighbors(idx, dist)


class KNNClassifier(_KNNBase):
    def fit(self, X, y):
        super().fit(X, y)
        self.classes_, self._codes = np.unique(self.y_, return_inverse=True)
        return self

    def proba_from_neighbors(self, idx, dist, k=None, weights=None):
        """Матрица вероятностей классов (n, n_classes) по первым k соседям."""
        k = k or self.k
        w = self._weights(dist[:, :k], weights or self.weights)
        codes = self._codes[idx[:, :k]]
        proba = np.zeros((len(idx), len(self.classes_)))
        for c in range(len(self.classes_)):
            proba[:, c] = (w * (codes == c)).sum(axis=1)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict_from_neighbors(self, idx, dist, k=None, weights=None):
        return self.classes_[self.proba_from_neighbors(idx, dist, k, weights).argmax(axis=1)]

    def predict_proba(self, X):
        """Вероятность класса classes_[1] (для бинарной задачи — «рост»)."""
        idx, dist = self.kneighbors(X)
        return self.proba_from_neighbors(idx, dist)[:, 1]


class KNNRegressor(_KNNBase):
    def predict_from_neighbors(self, idx, dist, k=None, weights=None):
        k = k or self.k
        w = self._weights(dist[:, :k], weights or self.weights)
        return (self.y_[idx[:, :k]] * w).sum(axis=1) / w.sum(axis=1)
