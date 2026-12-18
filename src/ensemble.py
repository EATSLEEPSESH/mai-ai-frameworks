"""Случайный лес поверх своего дерева решений (бэггинг + случайные подпространства).

Параметры соответствуют sklearn.ensemble.RandomForest*:
  n_trees          <-> n_estimators
  max_samples      <-> max_samples (доля обучающей выборки на дерево, выборка
                       С ВОЗВРАЩЕНИЕМ, как bootstrap=True в sklearn; 1.0 = классический бутстрап)
  max_features     <-> max_features (int — число признаков в узле, float — доля,
                       "sqrt" / "log2", None — все признаки)
  max_depth, min_samples_leaf — как у дерева.
"""

import numpy as np

from .tree import DecisionTree


class RandomForest:
    def __init__(self, task="classification", n_trees=100, max_depth=None,
                 min_samples_leaf=1, max_features="sqrt", max_samples=1.0,
                 random_state=42):
        self.task = task
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_samples = max_samples
        self.random_state = random_state

    def _n_features(self, d):
        mf = self.max_features
        if mf is None:
            return d
        if mf == "sqrt":
            return max(1, int(np.sqrt(d)))
        if mf == "log2":
            return max(1, int(np.log2(d)))
        if isinstance(mf, float):
            return max(1, int(mf * d))
        if isinstance(mf, (int, np.integer)):
            return int(min(mf, d))
        raise ValueError(f"неизвестное max_features={mf!r}")

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        n, d = X.shape
        self.n_features_in_ = d
        m = self._n_features(d)
        size = max(1, int(round(self.max_samples * n)))
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        for _ in range(self.n_trees):
            idx = rng.choice(n, size=size, replace=True)
            tree = DecisionTree(task=self.task, max_depth=self.max_depth,
                                min_samples_leaf=self.min_samples_leaf, max_features=m)
            tree.rng = rng  # общий генератор — у деревьев разные подпространства
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        return np.mean([t.predict_proba(X) for t in self.trees_], axis=0)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.task == "classification":
            return (self.predict_proba(X) >= 0.5).astype(int)
        return np.mean([t.predict(X) for t in self.trees_], axis=0)
