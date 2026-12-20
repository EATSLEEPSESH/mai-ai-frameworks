"""Общая часть всех ноутбуков: данные, разбиение train/val/test, метрики,
блочный бутстрап по датам, сохранение результатов и стандартные графики.

Схема оценки (одинаковая во всех лабораторных):
  1. train — обучение; скейлеры и прочие преобразования обучаются только на нём;
  2. val   — проверка гипотез и выбор гиперпараметров;
  3. test  — один финальный прогон выбранных моделей, ничего по нему не подбирается.
Между частями — зазор около месяца (больше самого длинного окна признаков, 20 дней).
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import metrics
from .prep import StandardScaler, chrono_split

SEED = 42

SHARE_FEATS = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20",      # лаги доходности
    "vol_5", "vol_20",                                            # волатильность
    "ma_ratio_5", "ma_ratio_20",                                  # отклонение от средних
    "hl_range", "oc_range",                                       # диапазон дня
    "vol_rel", "val_rel", "trd_rel",                              # относительные объёмы
    "rsi_14", "weekday", "month", "market_ret_1",                 # RSI, календарь, рынок
]
BOND_FEATS = [
    "YIELDCLOSE", "dyield_1", "dyield_5", "dyield_20",            # уровень и изменения доходности
    "ret_1", "ret_5", "vol_20",                                   # цена и её волатильность
    "dur_years", "COUPONPERCENT", "years_to_mat",                 # параметры выпуска
    "val_rel", "trd_rel", "price_pct",                            # ликвидность, цена в % номинала
    "yield_spread", "mkt_dyield_1",                               # относительно рынка той же валюты
    "is_fx", "is_floater",                                        # валютный выпуск, плавающий купон
]
CLF_TARGET, REG_TARGET = "target_up", "target_dy"

# границы частей; между ними зазор ~1 месяц
SPLITS = {
    "shares": dict(train_end="2024-06-30", val_start="2024-08-01",
                   val_end="2025-06-30", test_start="2025-08-01"),
    "bonds": dict(train_end="2025-09-30", val_start="2025-11-01",
                  val_end="2026-03-31", test_start="2026-05-01"),
}


def find_root(start=None):
    """Корень репозитория — первая папка вверх по дереву, где есть src/."""
    root = Path(start or Path.cwd()).resolve()
    while not (root / "src").exists() and root.parent != root:
        root = root.parent
    return root


def load_data(root):
    """Читает data/processed, режет на train/val/test, масштабирует по трейну."""
    root = Path(root)
    for name in ("shares_features.csv", "bonds_features.csv"):
        if not (root / "data" / "processed" / name).exists():
            raise FileNotFoundError(
                f"нет data/processed/{name}: выполните python scripts/fetch_moex.py "
                "и python scripts/build_features.py (см. README)")
    shares = pd.read_csv(root / "data/processed/shares_features.csv", parse_dates=["date"])
    bonds = pd.read_csv(root / "data/processed/bonds_features.csv", parse_dates=["date"])
    d = SimpleNamespace(shares=shares, bonds=bonds)
    d.sh_tr, d.sh_va, d.sh_te = chrono_split(shares, **SPLITS["shares"])
    d.bd_tr, d.bd_va, d.bd_te = chrono_split(bonds, **SPLITS["bonds"])
    for part in ("tr", "va", "te"):
        sh, bd = getattr(d, f"sh_{part}"), getattr(d, f"bd_{part}")
        setattr(d, f"Xc_{part}", sh[SHARE_FEATS].to_numpy("float32"))
        setattr(d, f"yc_{part}", sh[CLF_TARGET].to_numpy())
        setattr(d, f"Xr_{part}", bd[BOND_FEATS].to_numpy("float32"))
        setattr(d, f"yr_{part}", bd[REG_TARGET].to_numpy())
        setattr(d, f"dc_{part}", sh["date"].to_numpy())
        setattr(d, f"dr_{part}", bd["date"].to_numpy())
    # стандартизация: параметры только по трейну
    d.sc_c = StandardScaler().fit(d.Xc_tr)
    d.sc_r = StandardScaler().fit(d.Xr_tr)
    for part in ("tr", "va", "te"):
        setattr(d, f"Xc_{part}_s", d.sc_c.transform(getattr(d, f"Xc_{part}")))
        setattr(d, f"Xr_{part}_s", d.sc_r.transform(getattr(d, f"Xr_{part}")))
    return d


def split_summary(d):
    """Таблица: размеры, периоды, баланс классов / средняя цель по частям."""
    rows = []
    for task, pref, target in (("классификация (акции)", "sh", CLF_TARGET),
                               ("регрессия (облигации)", "bd", REG_TARGET)):
        for part, name in (("tr", "train"), ("va", "val"), ("te", "test")):
            df = getattr(d, f"{pref}_{part}")
            row = {"задача": task, "часть": name, "строк": len(df),
                   "дней": df["date"].nunique(), "бумаг": df["SECID"].nunique(),
                   "с": df["date"].min().date(), "по": df["date"].max().date()}
            if target == CLF_TARGET:
                row["доля роста"] = round(df[target].mean(), 4)
            else:
                row["ср. Δyield"] = round(df[target].mean(), 4)
                row["std Δyield"] = round(df[target].std(), 4)
                row["доля валютных"] = round(df["is_fx"].mean(), 3)
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- метрики

CLF_MAIN = ["roc_auc", "balanced_accuracy", "log_loss", "accuracy", "f1"]
REG_MAIN = ["rmse", "mae", "r2", "skill"]


def clf_eval(y, proba, threshold=0.5):
    """Метрики классификации (свои реализации из src/metrics.py)."""
    proba = np.asarray(proba, dtype=float)
    return metrics.classification_report(y, (proba >= threshold).astype(int), proba)


def reg_eval(y, pred):
    """Метрики регрессии Δyield; skill — относительно наивного прогноза Δ = 0."""
    return metrics.regression_report(y, pred, y_naive=np.zeros(len(y)))


def fmt(res, keys=None):
    keys = keys or [k for k in CLF_MAIN + REG_MAIN if k in res]
    return "  ".join(f"{k}={res[k]:.4f}" for k in keys if k in res)


# ------------------------------------------------- блочный бутстрап по датам

def block_bootstrap_idx(dates, n_boot=1000, block=5, seed=SEED):
    """Генератор наборов индексов строк: moving-block bootstrap по торговым дням.

    Все бумаги одного дня берутся вместе (они сильно коррелированы), подряд идущие
    дни — блоками по `block`, чтобы сохранить автокорреляцию. Число независимых
    единиц — это число дней, а не строк.
    """
    dates = np.asarray(dates)
    uniq, inv = np.unique(dates, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    n_days = len(uniq)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block))
    for _ in range(n_boot):
        starts = rng.integers(0, n_days - block + 1, size=n_blocks)
        days = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n_days]
        yield np.concatenate([order[bounds[i]:bounds[i + 1]] for i in days])


def bootstrap_table(dates, y, preds, metric, reference=None, n_boot=1000, block=5,
                    higher_is_better=True):
    """Оценка метрики и 95 % ДИ для каждой модели; при reference — ДИ разницы с ней.

    preds: {имя: прогноз/вероятность}; metric(y, p) -> float.
    Разница считается на одних и тех же бутстрап-выборках (парный бутстрап).
    """
    y = np.asarray(y)
    names = list(preds)
    point = {k: metric(y, preds[k]) for k in names}
    boots = {k: [] for k in names}
    for idx in block_bootstrap_idx(dates, n_boot=n_boot, block=block):
        for k in names:
            boots[k].append(metric(y[idx], np.asarray(preds[k])[idx]))
    rows = []
    for k in names:
        b = np.array(boots[k])
        row = {"модель": k, "оценка": point[k],
               "ДИ 2.5%": np.percentile(b, 2.5), "ДИ 97.5%": np.percentile(b, 97.5)}
        if reference is not None and k != reference:
            diff = b - np.array(boots[reference])
            sign = 1 if higher_is_better else -1
            row[f"Δ к «{reference}»"] = point[k] - point[reference]
            row["Δ 2.5%"] = np.percentile(diff, 2.5)
            row["Δ 97.5%"] = np.percentile(diff, 97.5)
            row["P(лучше)"] = float(np.mean(sign * diff > 0))
        rows.append(row)
    return pd.DataFrame(rows).set_index("модель")


# --------------------------------------------------------- хранение результатов

def _results_dir(root):
    p = Path(root) / "results"
    (p / "predictions").mkdir(parents=True, exist_ok=True)
    return p


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return round(float(v), 6)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def save_result(root, lab, task, impl, variant, split, params, values):
    """Строка в results/results.jsonl; ключ — (lab, task, impl, variant, split).

    impl: sklearn | own | dummy | naive; variant: baseline | improved | ...;
    split: val | test; params — гиперпараметры модели.
    """
    path = _results_dir(root) / "results.jsonl"
    rows = []
    if path.exists():
        rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]
    key = (lab, task, impl, variant, split)
    rows = [r for r in rows if (r["lab"], r["task"], r["impl"], r["variant"], r["split"]) != key]
    row = {"lab": lab, "task": task, "impl": impl, "variant": variant, "split": split,
           "params": _clean(params or {}),
           **{k: _clean(v) for k, v in values.items() if k not in ("tp", "fp", "tn", "fn")}}
    rows.append(row)
    rows.sort(key=lambda r: (r["lab"], r["task"], r["split"], r["impl"], r["variant"]))
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                    encoding="utf-8")
    return row


def save_predictions(root, lab, task, split, preds):
    """Прогнозы (вероятности/Δyield) моделей: results/predictions/<lab>_<task>_<split>.npz."""
    path = _results_dir(root) / "predictions" / f"{lab}_{task}_{split}.npz"
    data = dict(np.load(path)) if path.exists() else {}
    data.update({k: np.asarray(v, dtype=np.float32) for k, v in preds.items()})
    np.savez_compressed(path, **data)


def load_results(root):
    path = Path(root) / "results" / "results.jsonl"
    if not path.exists():
        raise FileNotFoundError("нет results/results.jsonl — запустите ноутбуки ЛР-1…5")
    return pd.read_json(path, lines=True)


def transfer_table(res, lab, task, metric_keys):
    """«бейзлайн → improved → прирост» для sklearn и своей реализации на val и test."""
    sub = res[(res.lab == lab) & (res.task == task)]
    rows = []
    for impl in ("sklearn", "own"):
        for split in ("val", "test"):
            b = sub[(sub.impl == impl) & (sub.variant == "baseline") & (sub.split == split)]
            i = sub[(sub.impl == impl) & (sub.variant == "improved") & (sub.split == split)]
            if b.empty or i.empty:
                continue
            for m in metric_keys:
                rows.append({"реализация": impl, "часть": split, "метрика": m,
                             "бейзлайн": b[m].iloc[0], "improved": i[m].iloc[0],
                             "прирост": i[m].iloc[0] - b[m].iloc[0]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- графики

def plot_roc(ax, y, probas, title="ROC-кривая"):
    for name, p in probas.items():
        fpr, tpr = metrics.roc_curve(y, p)
        ax.plot(fpr, tpr, lw=1.3, label=f"{name}: AUC={metrics.roc_auc(y, p):.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")


def plot_confusion(ax, y, pred, title="Матрица ошибок"):
    tp, fp, tn, fn = metrics.confusion(y, pred)
    m = np.array([[tn, fp], [fn, tp]])
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]}\n{m[i, j] / m.sum():.1%}", ha="center", va="center")
    ax.set_xticks([0, 1], ["прогноз: падение", "прогноз: рост"])
    ax.set_yticks([0, 1], ["факт: падение", "факт: рост"])
    ax.set_title(title); ax.grid(False)


def plot_fact_vs_pred(ax, y, pred, title="Факт против прогноза"):
    ax.scatter(pred, y, s=4, alpha=0.25)
    lim = np.percentile(np.abs(y), 99.5)
    ax.set_ylim(-lim, lim)
    plim = max(np.abs(pred).max(), 1e-3) * 1.1
    ax.set_xlim(-plim, plim)
    xs = np.linspace(-plim, plim, 10)
    ax.plot(xs, xs, "r--", lw=0.8, label="y = прогноз")
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("прогноз Δyield, п.п."); ax.set_ylabel("факт Δyield, п.п.")
    ax.set_title(title); ax.legend(fontsize=8)


def report(root, lab, task, split, y, models):
    """Считает метрики набора моделей, пишет их в results.jsonl и сохраняет прогнозы.

    models: список кортежей (impl, variant, params, prediction), где prediction —
    вероятность класса «рост» (классификация) или прогноз Δyield (регрессия).
    """
    rows = {}
    for impl, variant, params, pred in models:
        res = clf_eval(y, pred) if task == "classification" else reg_eval(y, pred)
        save_result(root, lab, task, impl, variant, split, params, res)
        rows[f"{impl} {variant}"] = res
    save_predictions(root, lab, task, split,
                     {f"{impl}|{variant}": pred for impl, variant, _, pred in models})
    keys = CLF_MAIN if task == "classification" else REG_MAIN
    return pd.DataFrame(rows).T[keys].astype(float)
