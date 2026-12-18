"""Дерево решений CART (своя реализация, векторный поиск разбиений).

Поддерживает две задачи:
  * classification — критерий Джини;
  * regression     — критерий дисперсии (MSE).

Гиперпараметры названы и работают как в sklearn: max_depth, min_samples_leaf,
max_features (число признаков, случайно выбираемых в каждом узле). Порог
разбиения — середина между соседними различными значениями признака, как в
sklearn, поэтому при одинаковых параметрах деревья совпадают (с точностью до
выбора между разбиениями с одинаковым выигрышем).

Дерево хранится плоскими массивами (feature_, threshold_, left_, right_, value_),
поэтому предсказание идёт векторно по всем объектам сразу, без цикла по строкам.
"""

import numpy as np


class DecisionTree:
    def __init__(self, task="classification", max_depth=6, min_samples_leaf=1,
                 max_features=None, random_state=42):
        assert task in ("classification", "regression")
        self.task = task
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    # ---------- обучение ----------
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        n, self.n_features_ = X.shape
        if self.task == "classification":
            self.classes_ = np.unique(y)
            y = np.searchsorted(self.classes_, y)  # коды классов 0..K-1
        else:
            y = y.astype(np.float64)
        self._feature, self._threshold, self._left, self._right, self._value = [], [], [], [], []
        self._build(X, y, np.arange(n), depth=0)
        self.feature_ = np.array(self._feature, dtype=np.int64)
        self.threshold_ = np.array(self._threshold, dtype=np.float64)
        self.left_ = np.array(self._left, dtype=np.int64)
        self.right_ = np.array(self._right, dtype=np.int64)
        self.value_ = np.array(self._value, dtype=np.float64)
        del self._feature, self._threshold, self._left, self._right, self._value
        return self

    def _leaf_value(self, y):
        if self.task == "classification":
            counts = np.bincount(y, minlength=len(self.classes_)).astype(float)
            return counts / counts.sum()
        return float(y.mean())

    def _new_node(self, value):
        self._feature.append(-1)
        self._threshold.append(0.0)
        self._left.append(-1)
        self._right.append(-1)
        self._value.append(value)
        return len(self._feature) - 1

    def _build(self, X, y, idx, depth):
        node = self._new_node(self._leaf_value(y[idx]))
        n = len(idx)
        if (self.max_depth is not None and depth >= self.max_depth) or n < 2 * self.min_samples_leaf:
            return node
        feat, thr, gain = self._best_split(X, y, idx)
        if feat is None or gain <= 1e-12:
            return node
        mask = X[idx, feat] <= thr
        self._feature[node], self._threshold[node] = feat, thr
        self._left[node] = self._build(X, y, idx[mask], depth + 1)
        self._right[node] = self._build(X, y, idx[~mask], depth + 1)
        return node

    def _best_split(self, X, y, idx):
        n = len(idx)
        feats = np.arange(self.n_features_)
        if self.max_features is not None and self.max_features < self.n_features_:
            feats = self.rng.choice(feats, size=self.max_features, replace=False)

        y_node = y[idx]
        best_gain, best_f, best_thr = 0.0, None, None
        min_leaf = max(1, self.min_samples_leaf)
        if self.task == "classification":
            n_classes = len(self.classes_)
            total = np.bincount(y_node, minlength=n_classes).astype(np.float64)
            parent = 1.0 - ((total / n) ** 2).sum()
        else:
            tot, tot2 = y_node.sum(), (y_node ** 2).sum()
            parent = tot2 / n - (tot / n) ** 2

        Xn = np.ascontiguousarray(X[idx][:, feats].T)  # строки — признаки узла
        for f, x in zip(feats, Xn):
            order = np.argsort(x, kind="mergesort")
            xs = x[order]
            ys = y_node[order]
            # позиция i: слева первые i объектов; резать можно только между разными значениями
            valid = np.nonzero(xs[:-1] < xs[1:])[0] + 1
            valid = valid[(valid >= min_leaf) & (valid <= n - min_leaf)]
            if len(valid) == 0:
                continue
            wl = valid.astype(np.float64)
            wr = n - wl
            if self.task == "classification":
                # накопленные счётчики классов слева от каждой позиции разреза
                left_cnt = np.empty((len(valid), n_classes), dtype=np.float64)
                for k in range(n_classes):
                    left_cnt[:, k] = np.cumsum(ys == k)[valid - 1]
                right_cnt = total[None, :] - left_cnt
                # wl·gini_l + wr·gini_r = n − Σ left²/wl − Σ right²/wr
                sq = (left_cnt ** 2).sum(axis=1) / wl + (right_cnt ** 2).sum(axis=1) / wr
                score = parent - (n - sq) / n
            else:
                cs = np.cumsum(ys)
                cs2 = np.cumsum(ys ** 2)
                sum_l, sq_l = cs[valid - 1], cs2[valid - 1]
                sum_r, sq_r = tot - sum_l, tot2 - sq_l
                var_l = np.clip(sq_l / wl - (sum_l / wl) ** 2, 0, None)
                var_r = np.clip(sq_r / wr - (sum_r / wr) ** 2, 0, None)
                score = parent - (wl * var_l + wr * var_r) / n
            j = int(np.argmax(score))
            if score[j] > best_gain:
                best_gain, best_f = float(score[j]), int(f)
                best_thr = float((np.float64(xs[valid[j] - 1]) + np.float64(xs[valid[j]])) / 2.0)
                # как в sklearn: если середина округлилась до правого значения — берём левое
                if np.float32(best_thr) >= xs[valid[j]]:
                    best_thr = float(xs[valid[j] - 1])
        return best_f, best_thr, best_gain

    # ---------- предсказание ----------
    def apply(self, X):
        """Номер листа для каждого объекта (векторный спуск по уровням)."""
        X = np.asarray(X, dtype=np.float32)
        node = np.zeros(len(X), dtype=np.int64)
        active = np.arange(len(X))
        while len(active):
            f = self.feature_[node[active]]
            internal = f >= 0
            active, f = active[internal], f[internal]
            if not len(active):
                break
            cur = node[active]
            go_left = X[active, f] <= self.threshold_[cur]
            node[active] = np.where(go_left, self.left_[cur], self.right_[cur])
        return node

    @property
    def n_leaves_(self):
        return int((self.feature_ < 0).sum())

    def predict(self, X):
        values = self.value_[self.apply(X)]
        if self.task == "classification":
            return self.classes_[values.argmax(axis=1)]
        return values

    def predict_proba(self, X):
        """Вероятность класса classes_[1] (бинарная классификация)."""
        return self.value_[self.apply(X)][:, 1]
