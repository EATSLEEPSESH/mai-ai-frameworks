"""Подготовка данных: масштабирование, винзоризация, хронологическое разбиение.

Все преобразователи обучаются (fit) только на обучающей части и затем
применяются к валидации и тесту без переобучения.
"""

import numpy as np
import pandas as pd


class StandardScaler:
    """Свой аналог sklearn StandardScaler: (x − mean) / std по трейну."""

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class RobustScaler:
    """(x − median) / IQR по трейну — устойчив к тяжёлым хвостам (аналог sklearn RobustScaler)."""

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.center_ = np.median(X, axis=0)
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        self.scale_ = q3 - q1
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.center_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class Winsorizer:
    """Обрезка каждого признака по квантилям трейна (по умолчанию 1 % и 99 %)."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.quantile(X, self.lower, axis=0)
        self.hi_ = np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def chrono_split(df, train_end, val_start, val_end, test_start, date_col="date"):
    """train: date <= train_end; val: [val_start, val_end]; test: date >= test_start.

    Между частями оставлен зазор (gap) — строки внутри него не используются нигде.
    Зазор больше самого длинного окна признаков (20 торговых дней), поэтому
    скользящие признаки валидации/теста не перекрываются с целями трейна.
    """
    d = pd.to_datetime(df[date_col])
    tr = df[d <= pd.Timestamp(train_end)]
    va = df[(d >= pd.Timestamp(val_start)) & (d <= pd.Timestamp(val_end))]
    te = df[d >= pd.Timestamp(test_start)]
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)
