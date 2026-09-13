"""Общие константы и помощники исследовательского пайплайна.

Здесь собрано то, что раньше было скопировано по три-четыре раза: нарезка на
квинтили, аннуализированный Sharpe, winsorisation внутри даты и признак
шортабельности. Одна реализация на всех: пока их было три, правка в одном
скрипте молча расходилась с двумя другими, и заметить это было не по чему —
таблицы в отчёте просто начинали противоречить друг другу.

Сетевые загрузчики пайплайна тоже живут по общему правилу: молчаливо
проглоченное исключение неотличимо от «данных в архиве нет», а это ровно тот
отказ, который смещает результат в сторону отрицательного вывода. Поэтому
отказы считаются и сверяются с MAX_FAILURE_SHARE.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .binance_archive import list_months

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Квинтили: верхний против нижнего. Пять корзин — стандарт портфельных
# сортировок, на который опираются цитируемые работы (см. README, раздел 4).
N_BUCKETS = 5
WEEKS_PER_YEAR = 52

# Sharpe на выборке короче этого — шум, а не оценка.
MIN_SHARPE_OBS = 10

# Winsorisation доходностей ВНУТРИ даты: три настоящих пампа (WIN, WRX, CFX)
# дают до +622% за неделю, и один такой в квинтиле из полусотни монет сдвигает
# недельную доходность на 11 процентных пунктов.
WINSOR_LOWER = 0.01
WINSOR_UPPER = 0.99

# Комиссия taker, Bybit VIP 0 (0.055% за сделку). Значение продублировано из
# crypto_project/crypto_analysis/trading/strategy_config.py ОСОЗНАННО:
# research/ не импортирует Django-конфиг, чтобы пайплайн запускался от одних
# только файлов. При смене тарифа править оба места.
TAKER_FEE = 0.00055

# Доля неудачных загрузок, выше которой собранные данные считаются негодными.
# Порог жёсткий намеренно: потерянный символ выглядит дальше по пайплайну не
# как отказ сети, а как «монета не торговалась».
MAX_FAILURE_SHARE = 0.005


def quintile_buckets(frame: pd.DataFrame, column: str, n_buckets: int = N_BUCKETS) -> pd.Series:
    """Номер квинтиля по column ВНУТРИ каждой даты, выровненный по индексу frame.

    Даты, где различных значений фактора меньше числа корзин, дают NaN: на них
    qcut разложил бы монеты по корзинам произвольно.

    Считается через ``transform``, а не ``apply``: apply, получив от всех групп
    Series с одинаковым индексом (вырожденный случай — одна дата), собирает из
    них DataFrame по строкам, и результат перестаёт быть рядом корзин.
    ``transform`` всегда возвращает ряд, выровненный по индексу входа.
    """

    def bucket(values: pd.Series) -> pd.Series:
        if values.nunique() < n_buckets:
            return pd.Series(np.nan, index=values.index)
        return pd.qcut(values, n_buckets, labels=False, duplicates="drop")

    return frame.groupby("date", sort=False)[column].transform(bucket)


def assign_buckets(frame: pd.DataFrame, column: str, n_buckets: int = N_BUCKETS) -> pd.DataFrame:
    """frame с колонкой bucket; строки, которым корзина не досталась, отброшены."""
    return frame.assign(bucket=quintile_buckets(frame, column, n_buckets)).dropna(subset=["bucket"])


def annualized_sharpe(series: pd.Series, min_obs: int = MIN_SHARPE_OBS) -> float:
    """Sharpe недельного ряда в годовом выражении."""
    clean = series.dropna()
    if len(clean) < min_obs:
        return float("nan")
    std = clean.std(ddof=1)
    if not np.isfinite(std) or std <= 0:
        return float("nan")
    return float(clean.mean() / std * np.sqrt(WEEKS_PER_YEAR))


def tstat(series: pd.Series) -> float:
    """t-статистика среднего недельного ряда.

    Ребаланс недельный, удержание семь дней, наблюдения не перекрываются,
    поэтому поправка на автокорреляцию не нужна.
    """
    clean = series.dropna()
    if len(clean) < 2:
        return float("nan")
    std = clean.std(ddof=1)
    if not np.isfinite(std) or std <= 0:
        return float("nan")
    return float(clean.mean() / (std / np.sqrt(len(clean))))


def winsorize_within_date(
    frame: pd.DataFrame,
    column: str,
    lower: float = WINSOR_LOWER,
    upper: float = WINSOR_UPPER,
) -> pd.Series:
    """Обрезка хвостов по перцентилям ВНУТРИ каждой даты."""
    grouped = frame.groupby("date", sort=False)[column]
    return grouped.transform(lambda s: s.clip(s.quantile(lower), s.quantile(upper)))


def attach_shortable(data: pd.DataFrame, perp_path: Path) -> pd.Series:
    """Признак «на дату t у монеты торговался USD-M перп».

    Point-in-time из самого архива: наличие месячного файла klines у перпа
    означает, что контракт в этом месяце торговался. Календарь готовит
    check_shortability.
    """
    perp = pd.read_parquet(perp_path)
    live = set(zip(perp["symbol"], perp["month"], strict=True))
    month = data["date"].dt.strftime("%Y-%m")
    return pd.Series(
        [(s, m) in live for s, m in zip(data["symbol"], month, strict=True)],
        index=data.index,
    )


def months_for(symbol: str, interval: str, market: str) -> tuple[str, list[str], bool]:
    """Месяцы, за которые у символа есть файлы klines, плюс признак успеха.

    Третий элемент отличает «такого символа в архиве нет» (пустой список при
    ok=True) от «архив не ответил» (пустой список при ok=False). Без этого
    сетевой сбой неотличим от отсутствия контракта и молча урезает календарь.
    """
    session = requests.Session()
    try:
        return symbol, list_months(symbol, interval, market, session), True
    except Exception:
        return symbol, [], False


def failures_within_tolerance(
    label: str, failed: int, total: int, tolerance: float = MAX_FAILURE_SHARE
) -> bool:
    """Печатает число отказов и говорит, остаётся ли их доля в допуске."""
    if not failed:
        return True
    share = failed / total if total else 1.0
    print(f"{label}: не удалось получить {failed:,} из {total:,} ({share:.2%})")
    return share <= tolerance
