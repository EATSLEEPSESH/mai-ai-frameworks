"""Линейная и логистическая регрессия (своя реализация).

Минимизируемые функции и соответствие параметрам sklearn (n — число объектов):

* LogisticRegressionGD:  mean(logloss) + l2/2 · ||w||²
  sklearn LogisticRegression минимизирует  C · Σ logloss + 1/2 · ||w||²,
  то есть это одна и та же задача при  C = 1 / (l2 · n).
* LinearRegressionGD:    1/2 · mean((Xw + b − y)²) + l2/2 · ||w||²
  sklearn Ridge минимизирует ||Xw + b − y||² + α · ||w||²  ->  α = l2 · n.
* RidgeRegressionClosedForm: (XᵀX + λI) w = Xᵀy, λ = α из sklearn Ridge.

Градиентный спуск идёт с шагом 1/L, где L — константа Липшица градиента
(для логистической потери L = λ_max(XᵀX/n)/4 + l2, для квадратичной
L = λ_max(XᵀX/n) + l2; λ_max считается степенным методом по центрированной
матрице с колонкой единиц). Такой шаг гарантирует монотонное убывание потерь,
поэтому никакой обрезки весов не нужно. По умолчанию используется ускоренный
вариант Нестерова (momentum) с адаптивным рестартом: если потери выросли, импульс
сбрасывается. Это тот же градиентный спуск, но на плохо обусловленных признаках
он сходится в десятки раз быстрее; accelerated=False даёт обычный GD.
Остановка — по норме градиента (tol) или по max_iter; число итераций — в n_iter_.
"""

import numpy as np


def _lambda_max(X, n_iter=100, seed=0):
    """Наибольшее собственное число XᵀX/n (степенной метод), X — с колонкой единиц."""
    n, d = X.shape
    v = np.random.default_rng(seed).normal(size=d)
    v /= np.linalg.norm(v)
    lam = 0.0
    for _ in range(n_iter):
        w = X.T @ (X @ v) / n
        lam_new = float(np.linalg.norm(w))
        if lam_new == 0:
            return 0.0
        v = w / lam_new
        if abs(lam_new - lam) < 1e-10 * max(lam_new, 1.0):
            break
        lam = lam_new
    return lam_new


class _GDBase:
    def __init__(self, l2=0.0, max_iter=5000, tol=1e-6, accelerated=True, verbose=False):
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.accelerated = accelerated
        self.verbose = verbose

    def _loss_grad(self, Xb, y, theta):
        raise NotImplementedError

    def _curvature(self):
        raise NotImplementedError

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        Xb = np.hstack([X, np.ones((n, 1))])       # последняя координата — свободный член
        L = self._curvature() * _lambda_max(Xb) + self.l2
        step = 1.0 / L
        theta = np.zeros(d + 1)
        z, t = theta.copy(), 1.0              # точка экстраполяции и параметр Нестерова
        prev_loss = np.inf
        self.loss_curve_ = []
        for it in range(1, self.max_iter + 1):
            point = z if self.accelerated else theta
            loss, grad = self._loss_grad(Xb, y, point)
            if self.accelerated and loss > prev_loss:   # рестарт: импульс увёл не туда
                z, t = theta.copy(), 1.0
                loss, grad = self._loss_grad(Xb, y, z)
                point = z
            self.loss_curve_.append(loss)
            prev_loss = loss
            if np.linalg.norm(grad) < self.tol:
                theta = point
                break
            new_theta = point - step * grad
            if self.accelerated:
                t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
                z = new_theta + (t - 1) / t_new * (new_theta - theta)
                t = t_new
            theta = new_theta
            if self.verbose and it % 500 == 0:
                print(f"  iter {it}: loss={loss:.6f} |grad|={np.linalg.norm(grad):.2e}")
        self.n_iter_ = it
        self.w_, self.b_ = theta[:-1], float(theta[-1])
        return self

    def _penalty(self, theta):
        w = theta[:-1]
        return 0.5 * self.l2 * float(w @ w), np.append(self.l2 * w, 0.0)  # b не штрафуем

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.w_ + self.b_


class LinearRegressionGD(_GDBase):
    def _curvature(self):
        return 1.0

    def _loss_grad(self, Xb, y, theta):
        err = Xb @ theta - y
        pen, pen_grad = self._penalty(theta)
        return 0.5 * float(np.mean(err ** 2)) + pen, Xb.T @ err / len(y) + pen_grad

    def predict(self, X):
        return self.decision_function(X)


class LogisticRegressionGD(_GDBase):
    def __init__(self, l2=1e-3, max_iter=5000, tol=1e-6, accelerated=True, verbose=False):
        super().__init__(l2=l2, max_iter=max_iter, tol=tol, accelerated=accelerated, verbose=verbose)

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))

    def _curvature(self):
        return 0.25

    def _loss_grad(self, Xb, y, theta):
        z = Xb @ theta
        p = self._sigmoid(z)
        # устойчивая форма logloss: log(1 + e^z) − y·z
        loss = float(np.mean(np.logaddexp(0.0, z) - y * z))
        pen, pen_grad = self._penalty(theta)
        return loss + pen, Xb.T @ (p - y) / len(y) + pen_grad

    def predict_proba(self, X):
        return self._sigmoid(self.decision_function(X))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


class RidgeRegressionClosedForm:
    """Замкнутое решение ridge: свободный член не штрафуется, λ = alpha sklearn Ridge."""

    def __init__(self, l2=1.0):
        self.l2 = l2

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, d = X.shape
        Xb = np.hstack([np.ones((n, 1)), X])
        reg = self.l2 * np.eye(d + 1)
        reg[0, 0] = 0.0
        A = Xb.T @ Xb + reg
        try:
            self.coef_ = np.linalg.solve(A, Xb.T @ y)
        except np.linalg.LinAlgError:
            # λ = 0 и мультиколлинеарность: псевдорешение
            self.coef_ = np.linalg.lstsq(A, Xb.T @ y, rcond=None)[0]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.hstack([np.ones((len(X), 1)), X]) @ self.coef_
