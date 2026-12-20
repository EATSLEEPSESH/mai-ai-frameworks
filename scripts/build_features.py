"""Построение признаков из сырых выгрузок MOEX ISS.

Акции (TQBR)    -> классификация: вырастет ли цена закрытия на следующей сессии.
Облигации (TQCB) -> регрессия: изменение доходности к погашению (п.п.) к следующей
                   сессии, Δyield = YIELDCLOSE[t+1] - YIELDCLOSE[t].

Что делается с сырыми данными (подробности — в README, раздел «Очистка»):

* Акции. Цены до даты сплита/консолидации пересчитываются по официальной таблице
  ISS (statistics/engines/stock/splits): GMKN и TRNFP 1:100, PLZL и T 1:10,
  VTBR 5000:1. Объём до события умножается на тот же коэффициент, оборот в рублях
  не меняется. В сырых данных на эти даты приходятся «доходности» −99 % и +466 000 %.
* Ряд каждой бумаги режется на непрерывные сегменты: если между соседними
  торговыми днями больше MAX_GAP_DAYS календарных дней (закрытие биржи в марте
  2022, долгие паузы в торгах облигацией), сдвиги и скользящие окна через такой
  разрыв не считаются, и «следующий день» не может оказаться через месяц.
* Рыночный фактор — медиана дневной доходности по всем акциям за день (а не
  среднее): одна бумага с аномальной доходностью не попадает во все строки дня.
* Облигации. Берутся только сделки с YIELDCLOSE в (0, 60] %, NUMTRADES >= 5,
  и отбрасываются одиночные «мусорные» принты, где доходность отклоняется от
  медианы предыдущих 10 наблюдений этого выпуска больше чем на 5 п.п.
  Бессрочные выпуски (нет даты погашения) и выпуск без дюрации исключены.
  Тип выпуска задают признаки is_fx (номинал в USD/EUR/CNY: замещающие и
  валютные выпуски) и is_floater; признака «это ОФЗ» нет, в режиме TQCB ОФЗ
  не торгуются.

Все признаки используют только прошлое и текущий день, цели — следующую сессию
внутри того же сегмента, поэтому заглядывания в будущее нет.
"""

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")

MAX_GAP_DAYS = 7          # разрыв в торгах, после которого ряд начинается заново
BOND_MIN_TRADES = 5       # минимум сделок за день, иначе YIELDCLOSE — случайный принт
BOND_MAX_YIELD = 60.0     # выше — дефолтные/технические сделки
BOND_SPIKE_PP = 5.0       # порог отклонения от медианы прошлых 10 наблюдений

# Таблица ISS statistics/engines/stock/splits (бумаги из выборки, 2021–2026).
# Если рядом лежит свежая выгрузка data/raw/splits.csv — берётся она.
SPLITS_FALLBACK = pd.DataFrame(
    [("2024-02-21", "TRNFP", 1, 100),
     ("2024-04-08", "GMKN", 1, 100),
     ("2024-07-15", "VTBR", 5000, 1),
     ("2025-03-27", "PLZL", 1, 10),
     ("2026-04-17", "T", 1, 10)],
    columns=["tradedate", "secid", "before", "after"])

FLOAT_FMT = "%.6g"


def load_splits():
    path = os.path.join(RAW, "splits.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return SPLITS_FALLBACK.copy()


def _prep(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["TRADEDATE"])
    for c in ("OPEN", "HIGH", "LOW", "CLOSE", "VOLUME", "VALUE", "NUMTRADES", "WAPRICE"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["CLOSE"] > 0]
    return df.sort_values(["SECID", "date"]).reset_index(drop=True)


def _segments(df):
    """Номер непрерывного сегмента торгов внутри бумаги."""
    gap = df.groupby("SECID")["date"].diff().dt.days
    brk = gap.isna() | (gap > MAX_GAP_DAYS)
    return brk.groupby(df["SECID"]).cumsum().astype(int)


def adjust_splits(df, splits):
    """Приводит цены и объёмы до сплита к масштабу после него."""
    df = df.copy()
    applied = []
    for _, s in splits.iterrows():
        mask = (df["SECID"] == s["secid"]) & (df["date"] < pd.Timestamp(s["tradedate"]))
        if not mask.any():
            continue
        k = float(s["before"]) / float(s["after"])   # 1:100 -> цена делится на 100
        for c in ("OPEN", "HIGH", "LOW", "CLOSE", "WAPRICE"):
            if c in df:
                df.loc[mask, c] = df.loc[mask, c] * k
        df.loc[mask, "VOLUME"] = df.loc[mask, "VOLUME"] / k
        applied.append(f"{s['secid']} {s['tradedate']} {s['before']}:{s['after']}")
    return df, applied


def build_shares():
    raw = _prep(pd.read_csv(os.path.join(RAW, "shares.csv"), low_memory=False))
    df, applied = adjust_splits(raw, load_splits())
    print("скорректированы сплиты:", "; ".join(applied))
    df["seg"] = _segments(df)
    g = df.groupby(["SECID", "seg"], group_keys=False)

    for lag in (1, 2, 3, 5, 10, 20):
        df[f"ret_{lag}"] = g["CLOSE"].transform(lambda s, l=lag: s.pct_change(l))
    # контроль: после корректировки не должно остаться «доходностей» сплита
    worst = df["ret_1"].abs().max()
    assert worst < 0.8, f"подозрительная дневная доходность {worst:.2f}"

    df["vol_5"] = g["ret_1"].transform(lambda s: s.rolling(5, min_periods=5).std())
    df["vol_20"] = g["ret_1"].transform(lambda s: s.rolling(20, min_periods=20).std())
    for w in (5, 20):
        ma = g["CLOSE"].transform(lambda s, w=w: s.rolling(w, min_periods=w).mean())
        df[f"ma_ratio_{w}"] = df["CLOSE"] / ma - 1.0

    df["hl_range"] = (df["HIGH"] - df["LOW"]) / df["CLOSE"]
    df["oc_range"] = (df["CLOSE"] - df["OPEN"]) / df["OPEN"].replace(0, np.nan)
    for col, name in (("VOLUME", "vol"), ("VALUE", "val"), ("NUMTRADES", "trd")):
        base = g[col].transform(lambda s: s.rolling(20, min_periods=20).mean())
        df[f"{name}_rel"] = df[col] / base.replace(0, np.nan)

    # RSI(14) по средним приростам/убыткам, внутри сегмента
    delta = g["CLOSE"].diff()
    key = [df["SECID"], df["seg"]]
    up = delta.clip(lower=0).groupby(key).transform(lambda s: s.rolling(14, min_periods=14).mean())
    down = (-delta).clip(lower=0).groupby(key).transform(lambda s: s.rolling(14, min_periods=14).mean())
    df["rsi_14"] = 100 - 100 / (1 + up / down.replace(0, 1e-9))

    df["weekday"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month

    # рыночный фактор: медиана доходностей всех бумаг за день (устойчива к выбросам)
    market = df.groupby("date")["ret_1"].median().rename("market_ret_1")
    df = df.merge(market, left_on="date", right_index=True, how="left")

    g = df.groupby(["SECID", "seg"], group_keys=False)
    df["next_ret"] = g["CLOSE"].shift(-1) / df["CLOSE"] - 1.0
    df["next_date"] = g["date"].shift(-1)

    feat = ["ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20", "vol_5", "vol_20",
            "ma_ratio_5", "ma_ratio_20", "hl_range", "oc_range", "vol_rel", "val_rel",
            "trd_rel", "rsi_14", "weekday", "month", "market_ret_1"]
    n0 = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feat + ["next_ret"])
    n_zero = int((df["next_ret"] == 0).sum())
    # нулевое изменение цены — ни рост, ни падение; таких строк ~0.6 %, убираем их,
    # чтобы не записывать молча в класс «падение»
    df = df[df["next_ret"] != 0].copy()
    df["target_up"] = (df["next_ret"] > 0).astype(int)
    print(f"shares: {n0} -> {len(df)} строк (окна прогрева и края сегментов), "
          f"убрано нулевых изменений: {n_zero}; признаков {len(feat)}")

    df[feat + ["next_ret"]].describe().to_csv(os.path.join(OUT, "shares_features_desc.csv"),
                                              float_format=FLOAT_FMT)
    df[["date", "SECID"] + feat + ["next_ret", "target_up"]].to_csv(
        os.path.join(OUT, "shares_features.csv"), index=False, float_format=FLOAT_FMT)
    return feat


def build_bonds():
    raw = pd.read_csv(os.path.join(RAW, "bonds.csv"), low_memory=False)
    df = _prep(raw)
    for c in ("YIELDCLOSE", "DURATION", "COUPONPERCENT"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["MATDATE"] = pd.to_datetime(df["MATDATE"], errors="coerce")

    # статические свойства выпуска: валюта номинала и тип купона
    info = raw.groupby("SECID").agg(unit=("FACEUNIT", "last"), btype=("BONDTYPE", "last"),
                                    cdet=("COUPON_DETAILS", "last"))
    info["is_fx"] = (info["unit"] != "RUB").astype(int)
    info["is_floater"] = (info["btype"].fillna("").str.contains("плавающ")
                          | info["cdet"].fillna("").str.contains("RUONIA|Ключевая")).astype(int)
    df = df.merge(info[["unit", "is_fx", "is_floater"]], left_on="SECID", right_index=True)

    n_raw = len(df)
    # бессрочные выпуски: нет даты погашения, доходность считается к колл-опциону
    perpetual = df.groupby("SECID")["MATDATE"].transform(lambda s: s.isna().all())
    no_dur = df.groupby("SECID")["DURATION"].transform(lambda s: s.isna().all())
    df = df[~perpetual & ~no_dur]
    n_issue = len(df)
    df = df[df["YIELDCLOSE"].notna() & (df["YIELDCLOSE"] > 0) & (df["YIELDCLOSE"] <= BOND_MAX_YIELD)]
    df = df[df["NUMTRADES"] >= BOND_MIN_TRADES].copy()
    n_liq = len(df)
    # одиночные выбросы: сравнение с медианой ПРЕДЫДУЩИХ 10 наблюдений выпуска
    med = df.groupby("SECID")["YIELDCLOSE"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=3).median())
    spike = (df["YIELDCLOSE"] - med).abs() > BOND_SPIKE_PP
    df = df[~spike].copy()
    print(f"bonds: {n_raw} строк с ценой; без бессрочных/без дюрации {n_issue}; "
          f"доходность (0, {BOND_MAX_YIELD:.0f}] и >= {BOND_MIN_TRADES} сделок: {n_liq}; "
          f"убрано выбросов: {int(spike.sum())}")

    df = df.reset_index(drop=True)
    df["seg"] = _segments(df)
    g = df.groupby(["SECID", "seg"], group_keys=False)
    df["dyield_1"] = df["YIELDCLOSE"] - g["YIELDCLOSE"].shift(1)
    df["dyield_5"] = df["YIELDCLOSE"] - g["YIELDCLOSE"].shift(5)
    df["dyield_20"] = df["YIELDCLOSE"] - g["YIELDCLOSE"].shift(20)
    df["ret_1"] = g["CLOSE"].transform(lambda s: s.pct_change(1))
    df["ret_5"] = g["CLOSE"].transform(lambda s: s.pct_change(5))
    df["vol_20"] = g["ret_1"].transform(lambda s: s.rolling(20, min_periods=20).std())
    df["dur_years"] = df["DURATION"] / 365.25
    df["years_to_mat"] = (df["MATDATE"] - df["date"]).dt.days / 365.25
    base_val = g["VALUE"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    base_trd = g["NUMTRADES"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["val_rel"] = df["VALUE"] / base_val.replace(0, np.nan)
    df["trd_rel"] = df["NUMTRADES"] / base_trd.replace(0, np.nan)
    df["price_pct"] = df["CLOSE"]          # цена облигации в ISS — уже % от номинала

    # «рынок» той же валютной группы за день: медианный уровень и медианное изменение
    grp = [df["date"], df["is_fx"]]
    df["yield_spread"] = df["YIELDCLOSE"] - df.groupby(grp)["YIELDCLOSE"].transform("median")
    df["mkt_dyield_1"] = df.groupby(grp)["dyield_1"].transform("median")

    df["next_yield"] = g["YIELDCLOSE"].shift(-1)
    df["target_dy"] = df["next_yield"] - df["YIELDCLOSE"]

    feat = ["YIELDCLOSE", "dyield_1", "dyield_5", "dyield_20", "ret_1", "ret_5", "vol_20",
            "dur_years", "COUPONPERCENT", "years_to_mat", "val_rel", "trd_rel", "price_pct",
            "yield_spread", "mkt_dyield_1", "is_fx", "is_floater"]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=feat + ["target_dy"])
    print(f"bonds: итог {len(df)} строк, {df['SECID'].nunique()} выпусков "
          f"({int(df.groupby('SECID')['is_fx'].first().sum())} валютных), признаков {len(feat)}")

    df[feat + ["target_dy"]].describe().to_csv(os.path.join(OUT, "bonds_features_desc.csv"),
                                               float_format=FLOAT_FMT)
    df[["date", "SECID", "unit"] + feat + ["next_yield", "target_dy"]].to_csv(
        os.path.join(OUT, "bonds_features.csv"), index=False, float_format=FLOAT_FMT)
    return feat


def main():
    os.makedirs(OUT, exist_ok=True)
    build_shares()
    build_bonds()


if __name__ == "__main__":
    main()
