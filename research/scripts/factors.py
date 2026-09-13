"""Кросс-секционные факторы из дневного OHLCV.

Все окна трейлинговые и заканчиваются на дате t включительно: закрытие дня t
в момент решения уже известно, заглядывания вперёд нет. Ни один фактор не
использует данных после t.

Капитализации на всю вселенную у нас нет — CoinGecko в старой БД покрывает
21 монету, а не 604. Поэтому turnover и size считаются от долларового
оборота, а не от капитализации. Это отход от раздела 4 протокола (README),
и он записан осознанно: работа про аномалии и экономические ограничения сама
формулирует эффект через объём (альфа сидит в монетах с долей <=0.5%
объёма), так что оборот здесь не суррогат, а рабочая величина.

Спред оценивается из high/low двумя независимыми оценками — Corwin & Schultz
(2012) и Abdi & Ranaldo (2017), полные ссылки в README. Протокол требует
сверить их между собой: если расходятся сильно, значит одна из реализаций
неверна.

Вход: дневная панель OHLCV (build_daily_panel).
Выход: библиотека, самостоятельно не запускается.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MOMENTUM_WINDOWS = (7, 14, 30, 60, 90)
VOL_WINDOW = 30
SPREAD_WINDOW = 30
TURNOVER_VOL_WINDOW = 30
AMIHUD_WINDOW = 30

_CS_DENOM = 3.0 - 2.0 * np.sqrt(2.0)


def _log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


def corwin_schultz_spread(
    high: pd.Series, low: pd.Series, window: int = SPREAD_WINDOW
) -> pd.Series:
    """Оценка спреда по двухдневным максимумам и минимумам, Corwin & Schultz (2012).

    beta  — сумма квадратов дневных log(H/L) за два подряд идущих дня;
    gamma — квадрат log(H/L) по объединённому двухдневному окну.
    Идея: дневной размах растёт с волатильностью пропорционально времени, а
    спред добавляется к каждому дню отдельно, поэтому их можно разделить.

    Отрицательные оценки по формуле возможны и по авторам заменяются нулём
    ДО усреднения.
    """
    hl = np.log(high / low) ** 2
    beta = hl + hl.shift(1)

    high2 = high.rolling(2).max()
    low2 = low.rolling(2).min()
    gamma = np.log(high2 / low2) ** 2

    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _CS_DENOM - np.sqrt(gamma / _CS_DENOM)
    spread = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    spread = spread.clip(lower=0.0)
    return spread.rolling(window, min_periods=window // 2).mean()


def abdi_ranaldo_spread(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = SPREAD_WINDOW
) -> pd.Series:
    """Оценка спреда по close относительно середины дневного диапазона,
    Abdi & Ranaldo (2017).

    Закрытие систематически отклоняется от середины диапазона на половину
    спреда, и знак отклонения меняется от дня ко дню. Ковариация соседних
    отклонений даёт квадрат спреда.

    В формуле участвует eta_{t+1}, то есть диапазон СЛЕДУЮЩЕГО дня. Как
    оценка спреда за период это корректно, но как фактор на дату t —
    заглядывание вперёд, поэтому готовый ряд сдвигается на день: значение,
    доступное на t, построено на данных не позднее t.
    """
    c = np.log(close)
    eta = (np.log(high) + np.log(low)) / 2.0
    product = (c - eta) * (c - eta.shift(-1))
    mean = product.rolling(window, min_periods=window // 2).mean()
    return (2.0 * np.sqrt(mean.clip(lower=0.0))).shift(1)


def _per_symbol(group: pd.DataFrame) -> pd.DataFrame:
    close = group["close"]
    high = group["high"]
    low = group["low"]
    dollar_volume = group["quote_volume"]

    out = pd.DataFrame(index=group.index)
    returns = _log_returns(close)

    for window in MOMENTUM_WINDOWS:
        out[f"mom_{window}"] = close / close.shift(window) - 1.0

    out["rev_7"] = -out["mom_7"]

    out["adv_30"] = dollar_volume.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).mean()
    out["size_proxy"] = np.log(out["adv_30"])

    log_volume = np.log(dollar_volume.replace(0.0, np.nan))
    out["turnover_vol"] = (
        log_volume.diff().rolling(TURNOVER_VOL_WINDOW, min_periods=TURNOVER_VOL_WINDOW // 2).std()
    )

    illiquid = returns.abs() / dollar_volume.replace(0.0, np.nan)
    out["amihud"] = illiquid.rolling(AMIHUD_WINDOW, min_periods=AMIHUD_WINDOW // 2).mean()

    out["rvol_30"] = returns.rolling(VOL_WINDOW, min_periods=VOL_WINDOW // 2).std()
    downside = returns.where(returns < 0)
    out["downside_vol"] = downside.rolling(VOL_WINDOW, min_periods=10).std()
    upside = returns.where(returns > 0)
    out["upside_vol"] = upside.rolling(VOL_WINDOW, min_periods=10).std()

    out["spread_cs"] = corwin_schultz_spread(high, low)
    out["spread_ar"] = abdi_ranaldo_spread(high, low, close)

    return out


FACTOR_COLUMNS = [f"mom_{w}" for w in MOMENTUM_WINDOWS] + [
    "rev_7",
    "adv_30",
    "size_proxy",
    "turnover_vol",
    "amihud",
    "rvol_30",
    "downside_vol",
    "upside_vol",
    "spread_cs",
    "spread_ar",
]

# Факторы, которые после кросс-секционного ранжирования НЕ тождественны ни
# одному другому. Два выпадают:
#   rev_7 = -mom_7          — знаковая копия;
#   size_proxy = log(adv_30) — монотонное преобразование.
# cross_sectional_rank считает rank(pct), а для него rank(-x) и rank(log x)
# выражаются через rank(x), то есть квинтили совпадают до перестановки, а пара
# (фактор, знак) даёт побитово тот же ряд доходностей. В сортировках это
# безобидно (две строки отчёта читаются легче под своими именами), но в
# поправке на перебор точные дубликаты завышают число попыток и искажают
# разброс пробных Sharpe, по которому считается планка DSR. Перебирать надо
# по этому кортежу, читать отчёт о сортах — по FACTOR_COLUMNS.
INDEPENDENT_FACTORS = tuple(c for c in FACTOR_COLUMNS if c not in {"rev_7", "size_proxy"})


def compute(panel: pd.DataFrame) -> pd.DataFrame:
    """Факторы для всей панели. Возвращает (symbol, date) + FACTOR_COLUMNS."""
    ordered = panel.sort_values(["symbol", "date"]).reset_index(drop=True)
    computed = ordered.groupby("symbol", group_keys=False, sort=False).apply(
        _per_symbol, include_groups=False
    )
    return pd.concat([ordered[["symbol", "date"]], computed], axis=1)


def cross_sectional_rank(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Нормировка ВНУТРИ каждой даты в равномерный ранг на [-0.5, 0.5].

    Без неё пулинг некорректен: значение фактора должно выражать положение
    монеты относительно остальных в тот же день, а не абсолютную величину,
    иначе модель выучит уровень рынка вместо кросс-секции.
    """
    columns = columns or [c for c in FACTOR_COLUMNS if c in frame.columns]
    ranked = frame.copy()
    grouped = ranked.groupby("date", sort=False)
    for column in columns:
        ranked[column] = grouped[column].transform(
            lambda s: s.rank(pct=True) - 0.5 if s.notna().sum() > 1 else np.nan
        )
    return ranked
