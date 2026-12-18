"""Градиентный бустинг на своих деревьях регрессии.

Схема та же, что у sklearn.ensemble.GradientBoosting*:

* regression — квадратичная потеря. Начальное приближение — среднее y,
  каждое дерево обучается на остатках y − F, значение листа — средний остаток.
* classification — логистическая потеря, работаем в логитах. Начальное
  приближение — log(p / (1 − p)) для доли класса 1. Дерево строится по
  антиградиенту g = y − p (критерий MSE), а значение каждого листа заменяется
  ньютоновским шагом  γ = Σ g / Σ p(1 − p)  по объектам листа — так же, как
  в sklearn. Затем F += learning_rate · γ.
* subsample < 1 — стохастический бустинг: каждое дерево видит случайную долю
  объектов без возвращения.

staged_* отдают предсказания после каждой итерации — по ним число деревьев
выбирается на валидации (аналог staged_predict в sklearn).
"""

import numpy as np

from .tree import DecisionTree


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class GradientBoosting:
    def __init__(self, task="regression", n_estimators=100, learning_rate=0.1,
                 max_depth=3, min_samples_leaf=1, subsample=1.0, random_state=42):
        assert task in ("classification", "regression")
        self.task = task
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=float)
        n = len(X)
        rng = np.random.default_rng(self.random_state)
        if self.task == "classification":
            p0 = np.clip(y.mean(), 1e-6, 1 - 1e-6)
            self.base_ = float(np.log(p0 / (1 - p0)))
        else:
            self.base_ = float(y.mean())
        raw = np.full(n, self.base_)

        self.trees_ = []
        for _ in range(self.n_estimators):
            if self.task == "classification":
                p = _sigmoid(raw)
                grad = y - p
            else:
                grad = y - raw
            if self.subsample < 1.0:
                idx = np.sort(rng.choice(n, size=max(1, int(self.subsample * n)), replace=False))
            else:
                idx = np.arange(n)
            tree = DecisionTree(task="regression", max_depth=self.max_depth,
                                min_samples_leaf=self.min_samples_leaf)
            tree.fit(X[idx], grad[idx])
            if self.task == "classification":
                # ньютоновское значение в каждом листе по объектам, на которых строилось дерево
                leaves = tree.apply(X[idx])
                num = np.bincount(leaves, weights=grad[idx], minlength=len(tree.value_))
                hess = p[idx] * (1 - p[idx])
                den = np.bincount(leaves, weights=hess, minlength=len(tree.value_))
                is_leaf = tree.feature_ < 0
                gamma = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
                tree.value_ = np.where(is_leaf, gamma, tree.value_)
            raw += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def staged_raw(self, X):
        """Логиты/прогнозы после 1, 2, …, n_estimators деревьев."""
        X = np.asarray(X, dtype=np.float32)
        raw = np.full(len(X), self.base_)
        for tree in self.trees_:
            raw = raw + self.learning_rate * tree.predict(X)
            yield raw

    def _raw(self, X):
        out = np.full(len(X), self.base_)
        for out in self.staged_raw(X):
            pass
        return out

    def predict_proba(self, X):
        return _sigmoid(self._raw(X))

    def predict(self, X):
        if self.task == "classification":
            return (self.predict_proba(X) >= 0.5).astype(int)
        return self._raw(X)
