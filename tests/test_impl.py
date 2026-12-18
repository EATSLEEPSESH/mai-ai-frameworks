"""Сверка своих метрик и моделей со sklearn на синтетических данных.

Запуск из корня репозитория:  python tests/test_impl.py   (или  python -m pytest tests)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn import metrics as skm                                   # noqa: E402
from sklearn.datasets import make_classification, make_regression   # noqa: E402
from sklearn.ensemble import (GradientBoostingClassifier,           # noqa: E402
                              GradientBoostingRegressor, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, Ridge          # noqa: E402
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor   # noqa: E402

from src import metrics                                              # noqa: E402
from src.boosting import GradientBoosting                            # noqa: E402
from src.ensemble import RandomForest                                # noqa: E402
from src.knn import KNNClassifier, KNNRegressor                      # noqa: E402
from src.linear import (LinearRegressionGD, LogisticRegressionGD,    # noqa: E402
                        RidgeRegressionClosedForm)
from src.tree import DecisionTree                                    # noqa: E402

RNG = np.random.default_rng(0)
Xc, yc = make_classification(n_samples=1500, n_features=8, n_informative=4, random_state=0)
Xr, yr = make_regression(n_samples=1500, n_features=8, noise=10.0, random_state=0)
Xc = Xc.astype(np.float32).astype(np.float64)  # значения точно представимы в float32, как в ноутбуках
Xr = Xr.astype(np.float32).astype(np.float64)


def test_metrics():
    y = RNG.integers(0, 2, 500)
    s = np.round(RNG.random(500), 2)          # с повторами — проверка связей в AUC
    p = (s >= 0.5).astype(int)
    assert abs(metrics.roc_auc(y, s) - skm.roc_auc_score(y, s)) < 1e-12
    assert abs(metrics.balanced_accuracy(y, p) - skm.balanced_accuracy_score(y, p)) < 1e-12
    assert abs(metrics.log_loss(y, s) - skm.log_loss(y, np.clip(s, 1e-15, 1 - 1e-15))) < 1e-9
    assert abs(metrics.f1_score(y, p) - skm.f1_score(y, p)) < 1e-12
    yt, yp = RNG.normal(size=300), RNG.normal(size=300)
    assert abs(metrics.rmse(yt, yp) - np.sqrt(skm.mean_squared_error(yt, yp))) < 1e-12
    assert abs(metrics.r2_score(yt, yp) - skm.r2_score(yt, yp)) < 1e-12
    fpr, tpr = metrics.roc_curve(y, s)
    assert abs(np.trapezoid(tpr, fpr) - skm.roc_auc_score(y, s)) < 1e-12


def test_knn():
    for w in ("uniform", "distance"):
        a = KNNClassifier(k=7, weights=w).fit(Xc[:1000], yc[:1000]).predict_proba(Xc[1000:])
        b = KNeighborsClassifier(7, weights=w).fit(Xc[:1000], yc[:1000]).predict_proba(Xc[1000:])[:, 1]
        assert np.abs(a - b).max() < 1e-9
        a = KNNRegressor(k=7, weights=w).fit(Xr[:1000], yr[:1000]).predict(Xr[1000:])
        b = KNeighborsRegressor(7, weights=w).fit(Xr[:1000], yr[:1000]).predict(Xr[1000:])
        assert np.abs(a - b).max() < 1e-6


def test_linear():
    n = 1000
    l2 = 1e-2
    a = LogisticRegressionGD(l2=l2, max_iter=20000, tol=1e-8).fit(Xc[:n], yc[:n])
    b = LogisticRegression(C=1.0 / (l2 * n), tol=1e-10, max_iter=10000).fit(Xc[:n], yc[:n])
    assert np.abs(a.w_ - b.coef_[0]).max() < 1e-4, (a.w_, b.coef_)
    r = Ridge(alpha=5.0).fit(Xr[:n], yr[:n])
    c = RidgeRegressionClosedForm(l2=5.0).fit(Xr[:n], yr[:n])
    assert np.abs(c.coef_[1:] - r.coef_).max() < 1e-6
    g = LinearRegressionGD(l2=5.0 / n, max_iter=20000, tol=1e-8).fit(Xr[:n], yr[:n])
    assert np.abs(g.w_ - r.coef_).max() < 1e-3


def test_tree():
    a = DecisionTree("classification", max_depth=5, min_samples_leaf=10).fit(Xc[:1000], yc[:1000])
    b = DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=0).fit(Xc[:1000], yc[:1000])
    assert np.abs(a.predict_proba(Xc[1000:]) - b.predict_proba(Xc[1000:])[:, 1]).max() < 1e-9
    a = DecisionTree("regression", max_depth=5, min_samples_leaf=10).fit(Xr[:1000], yr[:1000])
    b = DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=0).fit(Xr[:1000], yr[:1000])
    assert np.abs(a.predict(Xr[1000:]) - b.predict(Xr[1000:])).max() < 1e-6


def test_boosting():
    kw = dict(n_estimators=30, learning_rate=0.1, max_depth=3, min_samples_leaf=10)
    a = GradientBoosting("regression", **kw).fit(Xr[:1000], yr[:1000]).predict(Xr[1000:])
    b = GradientBoostingRegressor(criterion="squared_error", random_state=0, **kw).fit(
        Xr[:1000], yr[:1000]).predict(Xr[1000:])
    assert np.abs(a - b).max() < 1e-4 * np.abs(b).max()
    a = GradientBoosting("classification", **kw).fit(Xc[:1000], yc[:1000]).predict_proba(Xc[1000:])
    b = GradientBoostingClassifier(criterion="squared_error", random_state=0, **kw).fit(
        Xc[:1000], yc[:1000]).predict_proba(Xc[1000:])[:, 1]
    # первые итерации совпадают до 1e-16; позже возможна развилка при равном
    # выигрыше двух разбиений, поэтому проверяем среднее расхождение
    assert np.abs(a - b).mean() < 1e-3


def test_forest():
    # случайность разная, поэтому сверяем качество, а не прогнозы
    kw = dict(max_depth=6, min_samples_leaf=5, max_features=3, max_samples=0.7)
    a = RandomForest("classification", n_trees=60, **kw).fit(Xc[:1000], yc[:1000])
    b = RandomForestClassifier(n_estimators=60, random_state=0, **kw).fit(Xc[:1000], yc[:1000])
    auc_a = metrics.roc_auc(yc[1000:], a.predict_proba(Xc[1000:]))
    auc_b = metrics.roc_auc(yc[1000:], b.predict_proba(Xc[1000:])[:, 1])
    assert abs(auc_a - auc_b) < 0.02, (auc_a, auc_b)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
