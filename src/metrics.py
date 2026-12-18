"""Метрики качества: свои реализации (numpy), без sklearn."""

import numpy as np


def accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def confusion(y_true, y_pred):
    """Возвращает (tp, fp, tn, fn) для класса 1."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, fp, tn, fn


def precision_score(y_true, y_pred):
    tp, fp, _, _ = confusion(y_true, y_pred)
    return tp / (tp + fp) if tp + fp else 0.0


def recall_score(y_true, y_pred):
    tp, _, _, fn = confusion(y_true, y_pred)
    return tp / (tp + fn) if tp + fn else 0.0


def f1_score(y_true, y_pred):
    p, r = precision_score(y_true, y_pred), recall_score(y_true, y_pred)
    return 2 * p * r / (p + r) if p + r else 0.0


def balanced_accuracy(y_true, y_pred):
    """Среднее recall по двум классам — не зависит от их баланса (0.5 у константы)."""
    tp, fp, tn, fn = confusion(y_true, y_pred)
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    return (tpr + tnr) / 2.0


def log_loss(y_true, y_prob, eps=1e-15):
    y_true = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), eps, 1 - eps)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))


def _average_ranks(x):
    """Ранги 1..n, для одинаковых значений — средний ранг (векторно)."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    # границы групп одинаковых значений
    new = np.r_[True, xs[1:] != xs[:-1]]
    group = np.cumsum(new) - 1
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], len(xs)]
    avg = (starts + ends - 1) / 2.0 + 1.0
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = avg[group]
    return ranks


def roc_auc(y_true, y_score):
    """AUC через ранги (статистика Манна–Уитни, связи — средним рангом)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(y_score)
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def roc_curve(y_true, y_score):
    """Точки ROC-кривой (FPR, TPR) по всем порогам."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    order = np.argsort(-y_score, kind="mergesort")
    ys, ss = y_true[order], y_score[order]
    last = np.r_[ss[1:] != ss[:-1], True]       # последний объект каждой группы порога
    tps = np.cumsum(ys)[last]
    fps = np.cumsum(1 - ys)[last]
    return np.r_[0.0, fps / max(fps[-1], 1)], np.r_[0.0, tps / max(tps[-1], 1)]


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot else 0.0


def classification_report(y_true, y_pred, y_score=None):
    tp, fp, tn, fn = confusion(y_true, y_pred)
    out = {
        "accuracy": accuracy(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }
    if y_score is not None:
        out["roc_auc"] = roc_auc(y_true, y_score)
        out["log_loss"] = log_loss(y_true, y_score)
    return out


def regression_report(y_true, y_pred, y_naive=None):
    """RMSE, MAE, R²; если дан наивный прогноз — ещё skill = 1 − RMSE/RMSE_naive."""
    out = {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred),
           "r2": r2_score(y_true, y_pred)}
    if y_naive is not None:
        out["skill"] = 1.0 - out["rmse"] / rmse(y_true, y_naive)
    return out
